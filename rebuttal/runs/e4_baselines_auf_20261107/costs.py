#!/usr/bin/env python3
"""GPU-hour estimate and Slurm time limits for E4, from recorded costs only. CPU, reads only; writes data/gpu_hours.json.

Sources
  data/partner_sacct_20260919_20260927.psv   sacct of the partner's Table 6 jobs (read-only query, 2026-11-07)
  data/paper_reference.json                  Table 6 TPS / output tokens / fit seconds (paper_reference.py)
  rebuttal/runs/l1_lora_sweep_20261107/README.md section 7   S1 capture rates (Case A2 recapture only)

  python3 costs.py
"""
import statistics as st
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_e4 import PKG, SEEDS, TASKS, read, write  # noqa: E402

PSV = PKG / 'data/partner_sacct_20260919_20260927.psv'
LOAD_S = 40          # model load + warmup per evaluation job: OmniDraft eval elapsed - recorded generation seconds = 30-35 s


def sacct():
    rows = [l.split('|') for l in PSV.read_text().splitlines()]
    head = rows[0]
    return {r[0]: dict(zip(head, r)) for r in rows[1:]}


def elapsed(jobs, ids):
    return [int(jobs[str(i)]['ElapsedRaw']) for i in ids]


def recorded():
    J = sacct()
    ok = lambda i: J[str(i)]['State'] == 'COMPLETED'
    # SD2 drafter fine-tune (KL) fits, 2 GPUs: 9 consecutive jobs 2026-09-24/25; KiCad = the three > 600 s
    ft = [i for i in range(37482, 37491) if ok(i)]
    ft_s = elapsed(J, ft)
    assert len(ft_s) == 9 and sum(s > 600 for s in ft_s) == 3, ft_s
    rec = {'sd2ft_fit_2gpu': dict(kicad=st.mean(s for s in ft_s if s > 600), other=st.mean(s for s in ft_s if s <= 600),
                                  jobs=ft, seconds=ft_s)}
    # OmniDraft: 1-GPU fits (the evaluated checkpoints), 2-GPU timing fits, single-pass evaluations
    by_name = {}
    for i, j in J.items():
        if j['State'] == 'COMPLETED':
            by_name.setdefault(j['JobName'], []).append((i, int(j['ElapsedRaw']), j['AllocTRES']))
    def task_mean(fmt, gpus):
        out = {}
        for d in TASKS:
            v = [e for s in SEEDS for (i, e, tres) in by_name.get(fmt.format(d=d, s=s), []) if f'gres/gpu={gpus}' in tres]
            assert len(v) >= 3, (fmt, d, v)
            out[d] = st.mean(v[-3:])
        return out
    rec['omnidraft_fit_1gpu'] = task_mean('job_fit_{d}_s{s}_1gpu.sh', 1)
    rec['omnidraft_fit_2gpu_timing'] = task_mean('job_{d}_s{s}.sh', 2)
    rec['omnidraft_eval_1gpu'] = task_mean('job_{d}_s{s}.sh', 1)
    rec['unadapted_nanocoder_s42_eval'] = int(J['38236']['ElapsedRaw'])
    return rec


def estimate():
    ref = read(PKG / 'data/paper_reference.json')
    rec = recorded()
    tokens = {d: ref['omnidraft_measurements'][d]['42']['output_tokens'] for d in TASKS}   # greedy: same outputs per task
    tps = lambda arm: {d: st.mean(ref['cells'][arm][d][str(s)]['tps'] for s in SEEDS) for d in TASKS}
    un_tps = {d: st.mean((v if not isinstance(v, list) else st.mean(v)) for v in
                         (ref['unadapted'][d][str(s)]['tps'] for s in SEEDS)) for d in TASKS}
    gen_min = lambda t: {d: (tokens[d] / t[d] + LOAD_S) / 60 for d in TASKS}
    m = {}   # minutes per job, by (kind, task)
    m['fit_sd2ft'] = {d: rec['sd2ft_fit_2gpu']['kicad' if d == 'kicad' else 'other'] / 60 for d in TASKS}
    m['fit_omnidraft'] = {d: rec['omnidraft_fit_1gpu'][d] / 60 for d in TASKS}
    m['eval_omnidraft'] = {d: rec['omnidraft_eval_1gpu'][d] / 60 for d in TASKS}
    # Amendment 2: eval_speedup.py --objective auf --full disables the AR/unadapted cache, so every SD2-FT+AUF evaluation also
    # re-times the unadapted drafter in-process (AUF arm assumed as fast as the KL arm); the unadapted cells run the harness that
    # produced the Table 6 reference (eval_speedup.py --objective auf), which also times the SD2+AUF frozen checkpoint.
    gen_s = lambda t: {d: tokens[d] / t[d] for d in TASKS}   # noqa: E731
    g_un, g_ft, g_fr = gen_s(un_tps), gen_s(tps('sd2ft_kl')), gen_s(tps('sd2_auf_frozen'))
    m['eval_sd2ft'] = {d: (g_un[d] + g_ft[d] + LOAD_S) / 60 for d in TASKS}
    m['eval_unadapted'] = {d: (g_un[d] + g_fr[d] + LOAD_S) / 60 for d in TASKS}
    overhead = {'SD2-FT+AUF evaluations: in-process unadapted re-timing (9)': 3 * sum(g_un.values()) / 3600,
                'unadapted cells: SD2+AUF frozen re-timing (9)': 3 * sum(g_fr.values()) / 3600}
    m['eval_relayspec'] = gen_min(tps('relayspec_auf'))
    rs_fit = {d: ref['fit_cost']['sd2_doc'][f'RelaySpec/AUF/{ {"gsm8k": "GSM8K", "kicad": "KiCad", "nanocoder": "NanoCoder"}[d]}']['fit_seconds_2gpu'] for d in TASKS}
    m['fit_relayspec'] = {d: (rs_fit[d] + 60) / 60 for d in TASKS}
    # Case A2 recapture (Amendment 2), from the partner's own extraction logs (logs_feat_<task>_<split>_w<k>.log, DONE lines incl.
    # the ~20 s model load): GSM8K train 54.5-57.1 s per 1,024-row worker, eval 18-22 s per 32-row worker; NanoCoder 59-64 s / 20-22 s;
    # KiCad target-hidden-only 304-317 s per 1,024-row worker (0.29 s/row) -> one worker for 4,096 rows ~1,190 s, x1.5 for the
    # 5x larger 5-tap writes, eval ~45 s. Plus the manifest pass of e4_run.py (mmap-load every shard): 60 s, KiCad 300 s.
    m['capture'] = {'gsm8k': (4 * 56 + 4 * 20 + 60) / 60, 'nanocoder': (4 * 61 + 4 * 21 + 60) / 60,
                    'kicad': (1.5 * (20 + 4096 * 0.286) + 45 + 300) / 60}
    gpus = dict(fit_sd2ft=2, fit_omnidraft=1, fit_relayspec=2, eval_omnidraft=1, eval_sd2ft=1, eval_unadapted=1,
                eval_relayspec=1, capture=1)
    pf_min = 4.0   # bounded preflight (2 updates / 8 prompts) incl. load, observed 0.5-3 min for the partner's smoke jobs

    def gh(kind, n_per_task):
        return sum(m[kind][d] * n_per_task for d in TASKS) * gpus[kind] / 60
    stages = {
        'stage (CPU, copy + hash the partner tree)': 0.0,
        'fit preflights (6: 2 arms x 3 tasks, seed 42, 2 updates)': 3 * pf_min * (2 + 1) / 60,
        'eval preflights (9: 3 unadapted, 6 arm checkpoints of the fit preflight; +3 RelaySpec in A1)': 12 * pf_min / 60,
        'fits SD2-FT + AUF (9, 2 GPUs)': gh('fit_sd2ft', 3),
        'fits OmniDraft + AUF (9, 1 GPU, 4 accumulation steps)': gh('fit_omnidraft', 3),
        'evals SD2-FT + AUF (9, 1 pass)': gh('eval_sd2ft', 3),
        'evals OmniDraft + AUF (9, 1 pass)': gh('eval_omnidraft', 3),
        'unadapted (3 tasks x 3 passes)': gh('eval_unadapted', 3),
        'RelaySpec AUF control (9 paper checkpoints re-timed, 1 pass)': gh('eval_relayspec', 3),
    }
    core = sum(stages.values())
    optional = {
        'O1: own-loss Table 6 checkpoints re-timed (SD2-FT KL 9 + OmniDraft rKL 9)': gh('eval_sd2ft', 3) + gh('eval_omnidraft', 3),
        'A2: feature recapture with the partner capture code (3 tasks, 4,096 + 128 held-out) + bounded capture preflights':
            gh('capture', 1) + 3 * pf_min / 60,
        'A2: RelaySpec AUF refit on the recaptured data (9, 2 GPUs)': gh('fit_relayspec', 3),
    }
    # Slurm limits, about 2-3x the recorded/estimated duration (README 7); preflights 20 min
    limit = {
        'fit_sd2ft': {'gsm8k': 20, 'kicad': 40, 'nanocoder': 20},
        'fit_omnidraft': {'gsm8k': 25, 'kicad': 45, 'nanocoder': 25},
        'fit_relayspec': {'gsm8k': 15, 'kicad': 30, 'nanocoder': 15},
        'eval_omnidraft': {'gsm8k': 10, 'kicad': 60, 'nanocoder': 15},
        'eval_sd2ft': {'gsm8k': 15, 'kicad': 90, 'nanocoder': 20},     # Amendment 2: unadapted + arm in one job
        'eval_relayspec': {'gsm8k': 10, 'kicad': 45, 'nanocoder': 15},
        'eval_unadapted': {'gsm8k': 15, 'kicad': 100, 'nanocoder': 20},  # Amendment 2: unadapted + SD2+AUF frozen in one job
        'capture': {'gsm8k': 30, 'kicad': 120, 'nanocoder': 30},
        'preflight': 20, 'cpu': 240,   # cpu: staging may copy feature caches (A1) over NFS
    }
    for k, v in limit.items():
        if isinstance(v, dict):
            for d in TASKS:
                assert v[d] >= 2 * m[k][d] - 1e-9, (k, d, v[d], m[k][d])
    reserve = {
        'core': (3 * 20 * 3 + 12 * 20 + sum(limit['fit_sd2ft'][d] * 3 * 2 + limit['fit_omnidraft'][d] * 3 +
                                              (limit['eval_sd2ft'][d] + limit['eval_omnidraft'][d] + limit['eval_unadapted'][d] +
                                               limit['eval_relayspec'][d]) * 3 for d in TASKS)) / 60,
    }
    return dict(recorded=rec, minutes_per_job=m, gpus_per_job=gpus, stages_gpu_h=stages, core_gpu_h=core,
                optional_gpu_h=optional, overhead_gpu_h_included=overhead, totals=dict(core=core, core_plus_O1=core + list(optional.values())[0],
                                                     A2=core + list(optional.values())[1] + list(optional.values())[2]),
                limits_min=limit, reservation_gpu_h=reserve,
                notes=['SD2-FT fit minutes are the recorded KL fits; the frozen-drafter AUF fits were faster than KL '
                       '(176 vs 275 s), so this is an upper estimate. sd2_comparison2.md quotes ~3.6 GPU-h for its 9 fits '
                       '(includes overhead the sacct elapsed already contains).',
                       'Partner SD2-FT evaluation jobs took ~2 h on KiCad because the harness re-ran AR (no cached AR); E4 '
                       'binds --skip-ar (README D3, ar_disabled_by).',
                       'Amendment 2: SD2-FT+AUF evaluations include an in-process unadapted pass and the unadapted cells an '
                       'SD2+AUF frozen pass (overhead_gpu_h_included); both are inside the core estimate.'])


def main():
    e = estimate()
    write(PKG / 'data/gpu_hours.json', e)
    for k, v in e['stages_gpu_h'].items():
        print(f'{v:6.2f}  {k}')
    print(f"{e['core_gpu_h']:6.2f}  CORE (A1)")
    for k, v in e['optional_gpu_h'].items():
        print(f'{v:6.2f}  {k}')
    print({k: round(v, 2) for k, v in e['totals'].items()}, 'reservation core', round(e['reservation_gpu_h']['core'], 1))


if __name__ == '__main__':
    main()
