#!/usr/bin/env python3
"""Render blocks.json for the E2a 3-pass Modal campaign (launches nothing).

Cells (exactly E2a's, minus Chat): T1 codealpaca (matched t1), T1 code (canonical), T4 math, T4 gsm, T4 code
(canonical), T4 codealpaca (matched t2t4 seed 20260922 + native; seedext seeds 20260923/24).
Commands come from E2a make_jobs.cells() unchanged, except the wrapper path:
  rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval.py          -> modal_setup/e2a_3pass/e2a3_eval.py
  rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval_matched.py  -> modal_setup/e2a_3pass/e2a3_eval_matched.py
Every mapped checkpoint and every native gets timing passes 0, 1, 2. The T1 matched harness authorizes repetitions
only for mapped, so T1 CodeAlpaca native runs its pass-0 contract three times (one per block, separate containers
and output dirs); campaign_pass labels the repeat, harness_pass is 0.
One block = one cell x campaign pass (one container: native and mapped back to back on the same host).
Order inside a block (coordinator directive 2026-11-09): native first for passes 0 and 2, mapped first (then native)
for pass 1; mapped checkpoints in checkpoint order. Blocks are listed longest cell first (scheduling only).
"""
import importlib.util, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PKG = 'rebuttal/runs/e2a_fresh_transfer_20261106'
spec = importlib.util.spec_from_file_location('e2a_make_jobs', REPO / PKG / 'make_jobs.py')
mj = importlib.util.module_from_spec(spec); spec.loader.exec_module(mj)
WRAP = {f'{PKG}/e2a_eval.py': 'modal_setup/e2a_3pass/e2a3_eval.py',
        f'{PKG}/e2a_eval_matched.py': 'modal_setup/e2a_3pass/e2a3_eval_matched.py'}
CELLS = [('T1', 'code'), ('T4', 'math'), ('T4', 'code'), ('T4', 'codealpaca'), ('T1', 'codealpaca'), ('T4', 'gsm')]  # longest first


def main():
    ref = json.loads((HERE / 'ref/ref_runs.json').read_text())
    gen = {}
    for tag, passes in ref.items():
        j = json.loads((HERE / 'turing_ref' / passes['0']['file']).read_text())
        gen[tag] = sum(r['seconds'] for r in j['rows'])
    cells = mj.cells()
    blocks = []
    for pair, cohort in CELLS:
        entries = [c for c in cells if c['pair'] == pair and c['cohort'] == cohort]
        assert len(entries) in (3, 4), (pair, cohort, len(entries))
        for r in (0, 1, 2):
            runs = []
            for c in entries:
                tag = f"{c['pair']}_{c['cohort']}_{c['method']}" + (f"_{c['label']}" if c['label'] else '')
                hp = r if r in c['passes'] or c['method'] == 'mapped' else 0
                if c['method'] == 'native' and r not in c['passes']:
                    assert c['passes'] == [0] and pair == 'T1' and c['harness'] == 'matched'
                args = c['cmd'](hp, False)
                args = [WRAP[args[0]]] + args[1:]
                runs.append(dict(run_id=f'{tag}_p{r}', tag=tag, method=c['method'], label=c['label'], harness=c['harness'],
                                 checkpoint=c['checkpoint'], campaign_pass=r, harness_pass=hp, args=args,
                                 turing_gen_seconds=round(gen[tag], 1),
                                 timeout_s=int(max(1500, 2.2 * gen[tag] + 600))))
            nat = [x for x in runs if x['method'] == 'native']; mapped = [x for x in runs if x['method'] == 'mapped']
            assert len(nat) == 1
            runs = mapped + nat if r == 1 else nat + mapped
            blocks.append(dict(name=f'{pair}_{cohort}_p{r}', results_root='results_v2', pair=pair, cohort=cohort, campaign_pass=r, runs=runs,
                               est_minutes=round(sum(x['turing_gen_seconds'] for x in runs) / 60 + 1.5 * len(runs), 1)))
    (HERE / 'blocks.json').write_text(json.dumps(blocks, indent=1) + '\n')
    for b in blocks:
        print(b['name'], b['est_minutes'], 'min', [(x['run_id'], x['harness_pass']) for x in b['runs']])
    print('runs', sum(len(b['runs']) for b in blocks), 'est GPU-h', round(sum(b['est_minutes'] for b in blocks) / 60, 2))


if __name__ == '__main__':
    main()
