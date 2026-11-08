#!/usr/bin/env python3
"""E4 results (CPU, local): Table 6 metric for the two AUF arms and the same-campaign controls. Writes results.json/results.md.

  python3 aggregate.py --copy <local copy of the node package> [--o1]

Pre-registered metric (README 3.3), identical to Table 6:
  xunadapted(arm, task, seed) = mean per-request TPS of the arm's seed checkpoint / unadapted TPS of timing pass PASS_OF_SEED[seed]
  per task: mean +- sd over the 3 seeds; HM: harmonic mean over the 3 tasks of the per-task means; also HM per seed.
Secondary (reported, not used for claims): ratios against the mean of the 3 unadapted passes; tau; drift of the unadapted TPS
and of the RelaySpec control against Table 6.
"""
import argparse
import statistics as st
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_e4 import NEW_ARMS, NODE_PKG, OPTIONAL_O1, PASS_OF_SEED, PKG, SEEDS, TASK_LABEL, TASKS, read, run_dir, write  # noqa: E402

PAPER_ROWS = [('relayspec_auf', 'RelaySpec (five maps)', 'AUF', '32.8'), ('sd2ft_kl', 'SD$^2$ (steering + drafter fine-tuning)', 'forward KL', '626.6'),
              ('sd2_kl_frozen', 'SD$^2$, frozen drafter', 'forward KL', '44.6'), ('sd2_auf_frozen', 'SD$^2$, frozen drafter', 'AUF', '44.6'),
              ('omnidraft_rkl', 'OmniDraft (drafter LoRA r32)', 'reverse KL', '9.2')]
E4_ROWS = [('sd2ft_auf', 'SD$^2$ (steering + drafter fine-tuning)', 'AUF', '626.6'), ('omnidraft_auf', 'OmniDraft (drafter LoRA r32)', 'AUF', '9.2'),
           ('relayspec_auf', 'RelaySpec (five maps), control', 'AUF', '32.8')]
O1_ROWS = [('sd2ft_kl', 'SD$^2$ (steering + drafter fine-tuning), re-timed', 'forward KL', '626.6'),
           ('omnidraft_rkl', 'OmniDraft (drafter LoRA r32), re-timed', 'reverse KL', '9.2')]


def summarize(ratios):
    """ratios: {task: {seed: x}} -> per-task mean/sd, HM over task means, HM per seed (build_sd2.py arithmetic)."""
    means = {d: st.mean(ratios[d][s] for s in SEEDS) for d in TASKS}
    return dict(means=means, sd={d: st.stdev(ratios[d][s] for s in SEEDS) for d in TASKS},
                hm=st.harmonic_mean(list(means.values())),
                hm_by_seed=[st.harmonic_mean([ratios[d][s] for d in TASKS]) for s in SEEDS])


def result(copy, arm, d, seed=None, pass_=None):
    p = Path(str(run_dir('eval', arm, d, seed, pass_)).replace(NODE_PKG, str(copy))) / 'e4_result.json'
    r = read(p)
    return dict(tps=r.get('tps_mean_recomputed', r.get('tps_mean')), tau=r.get('tau'), n=r.get('n_prompts'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--copy', required=True)
    ap.add_argument('--o1', action='store_true')
    a = ap.parse_args()
    ref = read(PKG / 'data/paper_reference.json')
    un = {d: [result(a.copy, 'unadapted', d, pass_=p) for p in (0, 1, 2)] for d in TASKS}
    arms = list(NEW_ARMS) + ['relayspec_auf'] + (OPTIONAL_O1 if a.o1 else [])
    raw = {arm: {d: {s: result(a.copy, arm, d, seed=s) for s in SEEDS} for d in TASKS} for arm in arms}
    ratio = {arm: {d: {s: raw[arm][d][s]['tps'] / un[d][PASS_OF_SEED[s]]['tps'] for s in SEEDS} for d in TASKS} for arm in arms}
    ratio_meanref = {arm: {d: {s: raw[arm][d][s]['tps'] / st.mean(u['tps'] for u in un[d]) for s in SEEDS} for d in TASKS} for arm in arms}
    summ = {arm: summarize(ratio[arm]) for arm in arms}
    summ_meanref = {arm: summarize(ratio_meanref[arm]) for arm in arms}
    tau = {arm: {d: st.mean(raw[arm][d][s]['tau'] for s in SEEDS) for d in TASKS} for arm in arms}
    paper = ref['summary']
    drift = {d: dict(unadapted_tps_e4=[u['tps'] for u in un[d]], unadapted_tps_paper=[ref['unadapted'][d][str(s)]['tps'] for s in SEEDS],
                     relayspec_e4=summ['relayspec_auf']['means'][d], relayspec_paper=paper['relayspec_auf']['means'][d]) for d in TASKS}
    out = dict(metric='xunadapted, per-seed reference = unadapted pass PASS_OF_SEED[seed] (Table 6 structure)', ratios=ratio,
               summary=summ, summary_mean_reference=summ_meanref, tau=tau, raw=raw, unadapted=un, drift=drift,
               paper={k: paper[k] for k in paper})
    write(PKG / 'results.json', out)
    fmt = lambda s, d: f"{s['means'][d]:.3f} ± {s['sd'][d]:.3f}"
    lines = ['# E4 results: Table 6 baselines retrained with AUF', '',
             'Speedup over the unadapted DFlash drafter on the Table 6 held-out prompts (mean ± sd over seeds 42/43/44); HM over tasks.',
             'E4 rows use the unadapted drafter re-measured in the same campaign; paper rows are Table 6.', '',
             '| Method | Loss | Params (M) | Source | ' + ' | '.join(TASK_LABEL[d] for d in TASKS) + ' | HM |',
             '|---|---|---:|---|' + '---:|' * (len(TASKS) + 1)]
    for key, label, loss, params in PAPER_ROWS:
        s = paper[key]
        lines.append(f'| {label} | {loss} | {params} | Table 6 | ' + ' | '.join(fmt(s, d) for d in TASKS) + f" | {s['hm']:.3f} |")
    for key, label, loss, params in E4_ROWS + (O1_ROWS if a.o1 else []):
        s = summ[key]
        lines.append(f'| {label} | {loss} | {params} | E4 | ' + ' | '.join(fmt(s, d) for d in TASKS) + f" | {s['hm']:.3f} |")
    lines += ['', '## Same-campaign comparison (primary)', '']
    rs = summ['relayspec_auf']
    for key in NEW_ARMS:
        s = summ[key]
        lines.append(f"- {key}: HM {s['hm']:.3f} vs RelaySpec control {rs['hm']:.3f} (ratio {rs['hm'] / s['hm']:.3f}); per task " +
                     ', '.join(f"{TASK_LABEL[d]} {rs['means'][d] / s['means'][d]:.3f}" for d in TASKS) +
                     f"; RelaySpec leads on {sum(rs['means'][d] > s['means'][d] for d in TASKS)}/3 tasks and "
                     f"{sum(ratio['relayspec_auf'][d][x] > ratio[key][d][x] for d in TASKS for x in SEEDS)}/9 task-seeds")
    lines += ['', '## Drift checks', '', '| Task | unadapted TPS E4 (p0/p1/p2) | Table 6 (s42/43/44) | RelaySpec E4 | RelaySpec Table 6 |', '|---|---|---|---:|---:|']
    for d in TASKS:
        x = drift[d]
        lines.append(f"| {TASK_LABEL[d]} | {' / '.join(f'{v:.2f}' for v in x['unadapted_tps_e4'])} | "
                     f"{' / '.join(str(v) for v in x['unadapted_tps_paper'])} | {x['relayspec_e4']:.3f} | {x['relayspec_paper']:.3f} |")
    lines += ['', 'Secondary (mean of the three unadapted passes as reference): ' +
              ', '.join(f"{k} HM {v['hm']:.3f}" for k, v in summ_meanref.items())]
    (PKG / 'results.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
