#!/usr/bin/env python3
"""Download and aggregate the E2a 3-pass Modal campaign (v2); parity against Turing E2a (CPU only).

  python3 modal_setup/e2a_3pass/collect.py [--no-download]

1. `modal volume get relayspec-e2a3pass /results_v2` -> modal_setup/e2a_3pass/results/ (raw per-run JSONs, logs, gates).
2. Per run: mean request TPS and pooled tau (E2a aggregate.py definitions), plus the number of the 128 prompts whose
   greedy output_ids are identical to the Turing E2a run of the same run tag (pass 0).
3. Per cell (one container per pass: native and mapped back to back on one host):
   - per-pass ratio r_p = mean mapped TPS in pass-p container / native TPS in the same container (headline evidence);
   - spread = max r_p - min r_p; > 0.05 -> UNRELIABLE (no averaged value is reported as the result);
   - x native (mean of per-pass ratios) and pooled x native (mean of all mapped runs / mean of native passes, the
     pre-registered E2a formula) for reliable cells;
   - per-checkpoint x native = mean over passes of (checkpoint TPS / same-container native TPS);
   - native TPS mean and SD over passes, next to Turing E2a's native SD over its passes.
   tau parity (|tau_modal - tau_turing| <= 0.02) and identical outputs are the hard gate.
Writes summary.json and summary.md next to this file. Incomplete cells are reported as such, never imputed.
"""
import argparse, json, shutil, statistics, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RES = HERE / 'results'
TAU_TOL = 0.02
SPREAD_TOL = 0.05
PAIR = {'T1': 'T1 Qwen3-8B <- Qwen3-4B', 'T4': 'T4 Llama3.1-8B <- Qwen3-4B'}
FIT = {('T1', 'codealpaca'): 'CodeAlpaca -> CodeAlpaca (matched t1)', ('T1', 'code'): 'CodeAlpaca -> LiveCodeBench (canonical)',
       ('T4', 'math'): 'NuminaMath -> MATH (canonical)', ('T4', 'gsm'): 'NuminaMath -> GSM8K (canonical)',
       ('T4', 'code'): 'CodeAlpaca -> LiveCodeBench (canonical)',
       ('T4', 'codealpaca'): 'CodeAlpaca -> CodeAlpaca (matched t2t4 / seedext)'}
ORDER = [('T1', 'codealpaca'), ('T1', 'code'), ('T4', 'math'), ('T4', 'gsm'), ('T4', 'code'), ('T4', 'codealpaca')]


def load_rows(p):
    j = json.loads(Path(p).read_text())
    return j, {r['id']: r for r in j['rows']}


def sd(v):
    return statistics.stdev(v) if len(v) > 1 else None


def download():
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        subprocess.run(['modal', 'volume', 'get', '--force', 'relayspec-e2a3pass', '/results_v2', tmp], check=True,
                       stdout=subprocess.DEVNULL)
        src = Path(tmp) / 'results_v2'
        RES.mkdir(exist_ok=True)
        for p in src.rglob('*'):
            if p.is_file():
                q = RES / p.relative_to(src); q.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, q)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--no-download', action='store_true'); a = ap.parse_args()
    if not a.no_download:
        download()
    blocks = json.loads((HERE / 'blocks.json').read_text())
    ref_runs = json.loads((HERE / 'ref/ref_runs.json').read_text())
    e2a_sum = json.loads((REPO / 'rebuttal/runs/e2a_fresh_transfer_20261106/summary.json').read_text())
    e2a = {(c['pair'], c['cohort']): c for c in e2a_sum['cells']}
    ref_cache, runs = {}, {}
    for b in blocks:
        for run in b['runs']:
            rdir = RES / b['name'] / run['run_id']
            rr = rdir / 'run_result.json'
            if not rr.exists():
                continue
            res = json.loads(rr.read_text())
            if not res.get('complete'):
                runs[run['run_id']] = dict(res, block=b['name'], incomplete=True); continue
            out = [p for p in rdir.glob('evaluations/*/part0.json')] + [p for p in rdir.glob('matched_evaluations/*/*.json')]
            j, rows = load_rows(out[0])
            tag = run['tag']
            if tag not in ref_cache:
                ref_cache[tag] = load_rows(HERE / 'turing_ref' / ref_runs[tag]['0']['file'])[1]
            tref = ref_cache[tag]
            same = sum(rows[i]['output_ids'] == tref[i]['output_ids'] for i in rows if i in tref)
            runs[run['run_id']] = dict(res, block=b['name'], identical_outputs=same, n_compared=len(rows),
                                       output_file=str(out[0].relative_to(HERE)))
    cells = []
    for pair, cohort in ORDER:
        cb = [b for b in blocks if b['pair'] == pair and b['cohort'] == cohort]
        planned = [r for b in cb for r in b['runs']]
        done = [runs[r['run_id']] for r in planned if r['run_id'] in runs and not runs[r['run_id']].get('incomplete')]
        nat = [x for x in done if '_native' in x['tag']]
        mp = [x for x in done if '_mapped' in x['tag']]
        ec = e2a[(pair, cohort)]
        nat_tag = next(r['tag'] for r in planned if r['method'] == 'native')
        t_nat = [v['mean_tps'] for v in e2a_sum['runs'][nat_tag].values()]
        c = dict(pair=pair, cohort=cohort, fit=FIT[(pair, cohort)], planned_runs=len(planned), done_runs=len(done),
                 complete=len(done) == len(planned), native_runs=len(nat), mapped_runs=len(mp),
                 tau_violations=[x['run_id'] for x in done if abs(x['tau'] - x['turing_tau']) > TAU_TOL],
                 failed=[r['run_id'] for r in planned if runs.get(r['run_id'], {}).get('incomplete')],
                 turing_x_native=ec['x_native'], turing_tau_mapped=ec['mapped_tau'], turing_tau_native=ec['native_tau'],
                 turing_x_native_per_checkpoint=ec['x_native_per_checkpoint'],
                 turing_native_tps_mean=statistics.mean(t_nat), turing_native_tps_sd=sd(t_nat), turing_native_passes=len(t_nat))
        per_pass, per_ck = {}, {}
        for r in (0, 1, 2):
            nr = [x for x in nat if x['campaign_pass'] == r]; mr = [x for x in mp if x['campaign_pass'] == r]
            if nr and mr:
                per_pass[r] = statistics.mean(x['mean_tps'] for x in mr) / nr[0]['mean_tps']
                for x in mr:
                    per_ck.setdefault(x['tag'].split('_mapped_')[1], []).append(x['mean_tps'] / nr[0]['mean_tps'])
        c['x_native_by_pass'] = per_pass
        c['x_native_per_checkpoint'] = {k: statistics.mean(v) for k, v in sorted(per_ck.items())}
        c['passes_per_checkpoint'] = {k: len(v) for k, v in sorted(per_ck.items())}
        if nat:
            nt = [x['mean_tps'] for x in sorted(nat, key=lambda x: x['campaign_pass'])]
            c.update(native_tps_by_pass={x['campaign_pass']: x['mean_tps'] for x in nat}, native_tps_mean=statistics.mean(nt),
                     native_tps_sd=sd(nt), tau_native=statistics.mean(x['tau'] for x in nat),
                     identical_native=sum(x['identical_outputs'] for x in nat) / sum(x['n_compared'] for x in nat))
        if mp:
            c.update(tau_mapped=statistics.mean(x['tau'] for x in mp),
                     identical_mapped=sum(x['identical_outputs'] for x in mp) / sum(x['n_compared'] for x in mp),
                     mapped_tps_by_pass={r: statistics.mean(x['mean_tps'] for x in mp if x['campaign_pass'] == r)
                                         for r in sorted({x['campaign_pass'] for x in mp})})
        if per_pass:
            c['spread'] = max(per_pass.values()) - min(per_pass.values())
            c['reliable'] = c['spread'] <= SPREAD_TOL and not c['tau_violations']
            c['x_native_mean_of_passes'] = statistics.mean(per_pass.values())
            if nat and mp:
                c['x_native_pooled'] = statistics.mean(x['mean_tps'] for x in mp) / statistics.mean(x['mean_tps'] for x in nat)
        cells.append(c)
    (HERE / 'summary.json').write_text(json.dumps(dict(cells=cells, runs=runs), indent=1, sort_keys=True) + '\n')

    f3 = lambda v: '-' if v is None else f'{v:.3f}'
    L = ['| pair | fit -> cohort | x native (Modal; mean of per-pass ratios / pooled 3 ckpts x 3 passes over native 3 passes) '
         '| per-pass x native (same container) [spread] | per-checkpoint x native (Modal, same-container, mean over passes) '
         '| tau mapped / native (Modal) | tau mapped / native (Turing E2a) | outputs identical to Turing (mapped / native) '
         '| native TPS mean +- SD over passes: Modal / Turing | E2a Turing single-pass x native (per ckpt) | runs |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for c in cells:
        tpc = ', '.join(f"{v:.3f}" for v in c['turing_x_native_per_checkpoint'].values())
        tn = f"{c['turing_native_tps_mean']:.1f} +- {f3(c['turing_native_tps_sd'])} (n={c['turing_native_passes']})"
        if not c.get('x_native_by_pass'):
            L.append(f"| {PAIR[c['pair']]} | {c['fit']} | pending | | | | {c['turing_tau_mapped']:.2f} / {c['turing_tau_native']:.2f} | | "
                     f"- / {tn} | {c['turing_x_native']:.3f} ({tpc}) | {c['done_runs']}/{c['planned_runs']} |"); continue
        pp = ', '.join(f"p{k}: {v:.3f}" for k, v in sorted(c['x_native_by_pass'].items())) + f" [{c['spread']:.3f}]"
        pc = ', '.join(f"{k}: {v:.3f}" for k, v in c['x_native_per_checkpoint'].items())
        status = []
        if not c['complete']:
            status.append(f"PARTIAL {c['done_runs']}/{c['planned_runs']}")
        if c['tau_violations']:
            status.append(f"TAU PARITY FAIL {c['tau_violations']}")
        if c['spread'] > SPREAD_TOL:
            head = f"UNRELIABLE (per-pass spread {c['spread']:.3f} > {SPREAD_TOL})"
        else:
            head = f"**{c['x_native_mean_of_passes']:.3f}** / {f3(c.get('x_native_pooled'))}"
        if status:
            head += ' ' + '; '.join(status)
        nm = (f"{c['native_tps_mean']:.1f} +- {f3(c['native_tps_sd'])}" if 'native_tps_mean' in c else '-')
        L.append(f"| {PAIR[c['pair']]} | {c['fit']} | {head} | {pp} | {pc} | {c['tau_mapped']:.3f} / {c['tau_native']:.3f} "
                 f"| {c['turing_tau_mapped']:.3f} / {c['turing_tau_native']:.3f} | {c['identical_mapped']:.1%} / {c['identical_native']:.1%} "
                 f"| {nm} / {tn} | {c['turing_x_native']:.3f} ({tpc}) | {c['done_runs']}/{c['planned_runs']} |")
    L += ['', '| run | block | mean TPS | tau Modal | tau Turing | diff | identical outputs | wall s | GPU state before run |',
          '|---|---|---|---|---|---|---|---|---|']
    for rid, x in sorted(runs.items()):
        if x.get('incomplete'):
            L.append(f"| {rid} | {x['block']} | INCOMPLETE rc={x.get('returncode')} | | | | | {x.get('wall_seconds')} | |"); continue
        L.append(f"| {rid} | {x['block']} | {x['mean_tps']:.2f} | {x['tau']:.4f} | {x['turing_tau']:.4f} | {x['tau'] - x['turing_tau']:+.4f} "
                 f"| {x['identical_outputs']}/{x['n_compared']} | {x['wall_seconds']} | {x.get('gpu_state_before', '')} |")
    (HERE / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
