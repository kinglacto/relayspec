#!/usr/bin/env python3
"""E2a Amendment A2: 3-pass summary of the six rebuttal cells (CPU only). Never touches results.md / summary.json.

Usage: aggregate_3pass.py <node package copy>   (after audit_3pass.py --stage check <copy>)
Per run, metrics exactly as aggregate.py: mean request TPS (output tokens / request seconds, averaged over the 128
requests) and pooled tau (sum of acceptance lengths / steps, incl. bonus).
Per cell (definition unchanged, README A2):
  x native (3-pass) = mean mapped TPS over checkpoints x passes {0,1,2} / mean native TPS over passes {0,1,2}
  native passes: T1 CodeAlpaca = pass 0 + the two same-contract repeats (rep/p1, rep/p2); all other cells = the
  original passes 0/1/2 (2026-11-06/07).
Diagnostics (not the reported metric): pass-0-only x native (= results.md), per-checkpoint day split (mean of new
passes / pass 0, identical outputs), and for cells whose native was not re-run as a pass, the session-matched ratio
mean mapped passes {1,2} / mean native session reference {1,2} (same Slurm jobs, same GPUs).
A run whose pooled tau differs from its pass 0 (audit_3pass_check.json) is excluded and its cell marked unusable.
Writes summary_3pass.json and results_3pass.md.
"""
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e2a3_plan import CELLS, SFX, cell_entries, read  # noqa: E402
from audit_3pass import index_runs  # noqa: E402

NAMES = {'T1': 'T1 Qwen3-8B <- Qwen3-4B', 'T4': 'T4 Llama3.1-8B <- Qwen3-4B'}
FIT = {'codealpaca': 'CodeAlpaca -> CodeAlpaca', 'code': 'CodeAlpaca -> LiveCodeBench', 'math': 'NuminaMath -> MATH',
       'gsm': 'NuminaMath -> GSM8K'}
PAPER = {('T1', 'codealpaca'): 0.936, ('T1', 'code'): 0.964, ('T4', 'math'): 0.946, ('T4', 'gsm'): 0.710,
         ('T4', 'code'): 0.950, ('T4', 'codealpaca'): 0.761}  # results.md column "Paper (Table 3, original prompts)"


def metrics(j, src_file):
    rows = j['rows']; acc = [x for r in rows for x in r['acceptance_lengths']]
    return dict(mean_tps=st.mean(len(r['output_ids']) / r['seconds'] for r in rows), tau=sum(acc) / len(acc),
                job_id=j.get('job_id'), gpu=j.get('gpu_name'), file=src_file)


def main():
    src = Path(sys.argv[1]).resolve()
    plan = read(HERE / f'validation/e2a3_plan{SFX}.json')
    chk = read(HERE / f'audit_3pass_check{SFX}.json')
    status = {(c['tag'], c['kind'], c['new_pass']): c for c in chk['cases']}
    base = index_runs(src)
    cells, md_rows, md_ck, notes = [], [], [], []
    for pair, cohort in CELLS:
        entries = cell_entries(pair, cohort)
        nat = next(p for p in entries if p['method'] == 'native')
        maps = [p for p in entries if p['method'] == 'mapped']
        bad = []
        mapped = {}
        for p in maps:
            mapped[p['label']] = {}
            for r in (0, 1, 2):
                if (p['tag'], r) not in base:
                    continue
                f, j = base[(p['tag'], r)]
                if r > 0:
                    s = status.get((p['tag'], 'mapped', r))
                    if not s or s['problems']:
                        bad.append(f"{p['tag']} p{r}: {s['problems'] if s else 'not checked'}"); continue
                mapped[p['label']][r] = metrics(j, f)
        native, ref = {}, {}
        for r in (0, 1, 2):
            if (nat['tag'], r) in base and (r == 0 or nat['passes'] != [0]):
                f, j = base[(nat['tag'], r)]; native[r] = metrics(j, f)
        for run in plan['runs']:
            if run['cell'] != f'{pair}_{cohort}' or run['method'] != 'native':
                continue
            s = status.get((run['tag'], run['kind'], run['new_pass']))
            if not s or s['problems']:
                bad.append(f"{run['tag']} {run['kind']} p{run['new_pass']}: {s['problems'] if s else 'not checked'}"); continue
            m = metrics(read(src / run['output']), run['output'])
            if run['kind'] == 'native_rep':
                native[run['new_pass']] = m
            else:
                ref[run['new_pass']] = m
        all_m = [v for d in mapped.values() for v in d.values()]
        complete = (not bad and len(native) == 3 and all(len(d) == 3 for d in mapped.values()))
        n3 = st.mean(v['mean_tps'] for v in native.values())
        m3 = st.mean(v['mean_tps'] for v in all_m)
        # results.md denominator: T1 matched native pass 0 only; other cells the 3 original native passes
        n0 = native[0]['mean_tps'] if nat['passes'] == [0] else st.mean(native[r]['mean_tps'] for r in (0, 1, 2))
        m0 = st.mean(d[0]['mean_tps'] for d in mapped.values())
        new = [d[r]['mean_tps'] for d in mapped.values() for r in (1, 2) if r in d]
        cell = dict(pair=pair, cohort=cohort, complete=complete, usable=complete, problems=bad,
                    mapped_checkpoints=len(mapped), mapped_passes={lab: sorted(d) for lab, d in mapped.items()},
                    native_passes=sorted(native), native_source=('pass 0 + same-contract repeats rep/p1, rep/p2 (A2)'
                                                                if nat['passes'] == [0] else 'original passes 0/1/2'),
                    x_native_3pass=m3 / n3, mapped_tps_3pass=m3, native_tps_3pass=n3,
                    x_native_pass0=m0 / n0,
                    x_native_per_checkpoint_3pass={lab: st.mean(v['mean_tps'] for v in d.values()) / n3 for lab, d in mapped.items()},
                    day_split_per_checkpoint={lab: (st.mean(d[r]['mean_tps'] for r in (1, 2) if r in d) / d[0]['mean_tps'])
                                              for lab, d in mapped.items() if any(r in d for r in (1, 2))},
                    mapped_tau=st.mean(v['tau'] for v in all_m), native_tau=st.mean(v['tau'] for v in native.values()),
                    mapped_tau_by_pass={lab: {r: v['tau'] for r, v in d.items()} for lab, d in mapped.items()},
                    native_tau_by_pass={r: v['tau'] for r, v in native.items()},
                    mapped=mapped, native=native, native_session_ref=ref)
        if ref and new:
            cell['session_ref_native_tps'] = st.mean(v['mean_tps'] for v in ref.values())
            cell['x_native_session_matched_p12'] = st.mean(new) / cell['session_ref_native_tps']
            cell['native_ref_vs_original'] = cell['session_ref_native_tps'] / st.mean(native[r]['mean_tps'] for r in (1, 2))
        if nat['passes'] == [0] and all(r in native for r in (1, 2)) and new:
            cell['x_native_new_passes_only'] = st.mean(new) / st.mean(native[r]['mean_tps'] for r in (1, 2))
        cells.append(cell)
        rng = list(cell['x_native_per_checkpoint_3pass'].values())
        taus_ok = 'identical to pass 0' if complete else 'SEE PROBLEMS'
        md_rows.append(f"| {NAMES[pair]} | {FIT[cohort]} | {cell['x_native_pass0']:.3f} | **{cell['x_native_3pass']:.3f}** "
                       f"({min(rng):.3f}–{max(rng):.3f}) | {PAPER[(pair, cohort)]:.3f} | {cell['mapped_tau']:.2f} / {cell['native_tau']:.2f} | "
                       f"{taus_ok} | {len(mapped)} × {min(len(d) for d in mapped.values())} | {len(native)} |"
                       + ('' if complete else ' INCOMPLETE'))
        ds = cell['day_split_per_checkpoint']
        md_ck.append(f"| {pair} {FIT[cohort]} | " + ', '.join(f'{lab}: {v:+.1%}' for lab, v in ((l, x - 1) for l, x in ds.items()))
                     + f" | {cell.get('x_native_session_matched_p12', float('nan')):.3f} | "
                     + (f"{cell['native_ref_vs_original'] - 1:+.1%}" if 'native_ref_vs_original' in cell else
                        f"(native re-run as passes 1–2; new-passes-only x native {cell.get('x_native_new_passes_only', float('nan')):.3f})")
                     + ' |')
    out = dict(cells=cells, check_passed=chk['passed'], node_copy=str(src))
    (HERE / f'summary_3pass{SFX}.json').write_text(json.dumps(out, indent=1) + '\n')
    jobs = sorted({c['job_id'] for c in chk['cases'] if c.get('job_id')})
    md = ['# E2a Amendment A2 results — 3 timing passes on the fresh cohorts', '',
          'README.md Amendment A2. Pass 0 = the E2a runs of 2026-11-06/07 (results.md, unchanged). Passes 1–2 = A2 runs on node08 '
          f"(Slurm jobs {', '.join(map(str, jobs))}). Machine summary: `summary_3pass.json`; audits `audit_3pass_release.json`, "
          '`audit_3pass_check.json`.', '',
          'x native (3-pass) = mean mapped request throughput over checkpoints × timing passes {0,1,2} / mean native throughput '
          'over its 3 passes, on the same fresh cohort. Native passes: T1 CodeAlpaca = pass 0 + 2 same-contract repeats run in '
          'the A2 jobs (the T1 harness allows timing passes > 0 for mapped only); all other cells = the original 3 passes '
          '(2026-11-06/07). tau = pooled tokens per verification step; every new run reproduced pass 0 exactly (outputs and tau) '
          'unless marked.', '',
          '| Pair | Fit data → fresh cohort | x native, pass 0 only (results.md) | **x native, 3 passes** (per-checkpoint range) | '
          'Paper (Table 3) | tau mapped / native | tau parity, new passes | mapped ckpts × passes | native passes |',
          '|---|---|---|---|---|---|---|---|---|', *md_rows, '',
          '## Diagnostics: day drift (not the reported metric)', '',
          'Pass 0 ran 2026-11-06/07; passes 1–2 ran in the A2 jobs. Identical outputs, so throughput differences are timing only. '
          'Session-matched = mean mapped passes 1–2 / mean of the native session reference run in the same jobs (diagnostic '
          're-run of native passes 1–2 into rep/; not used in x native).', '',
          '| Cell | Mapped day split per checkpoint (mean p1–2 vs p0) | Session-matched x native (p1–2) | Native session ref vs original p1–2 |',
          '|---|---|---|---|', *md_ck, '']
    if any(c['problems'] for c in cells):
        md += ['## Problems', ''] + [f"- {c['pair']} {c['cohort']}: {p}" for c in cells for p in c['problems']] + ['']
    (HERE / f'results_3pass{SFX}.md').write_text('\n'.join(md))
    for c in cells:
        print(f"{c['pair']} {c['cohort']:<10} x3 {c['x_native_3pass']:.3f}  p0 {c['x_native_pass0']:.3f}  "
              f"session {c.get('x_native_session_matched_p12', float('nan')):.3f}  tau {c['mapped_tau']:.3f}/{c['native_tau']:.3f}  "
              f"{'OK' if c['complete'] else 'INCOMPLETE ' + str(c['problems'])}")


if __name__ == '__main__':
    main()
