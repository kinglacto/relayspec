#!/usr/bin/env python3
"""Pre-registered learning-rate selection on L1's frozen 64-prompt DEV split (CPU, local). Writes selection.json.

  python3 -B l1b_select.py <node package copy>

The rule is L1's (rebuttal/runs/l1_lora_sweep_20261107/select_lr.py, README 2.4), imported unchanged: its load()
(checks every dev row against L1's frozen dev split: IDs and prompt token IDs) and its choose():
  candidates = the four LRs whose subset-43 fit completed and whose export passed the independent audit, one timing
  pass on the 64 dev prompts; metric = dev mean request TPS (paper aggregate.metrics); every LR within 2% of the best
  TPS is tied; among tied LRs the higher pooled acceptance tau wins, then the higher TPS, then the smaller LR.
  Diverged/failed fits are not retried; if all four fail, the (arm, target) has no selected configuration.
Applied separately to each (L1b stage-1 arm, target). No dev native is run in L1b (README D3): the dev x native
column is informational and uses L1's same-split native (L1 selection.json dev_native).
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1b import L1, DOMAINS, S1_KINDS, LRS, SWEEP_SUBSET, TIE_BAND, run_id, read, write, verify_pins, load_l1, require  # noqa: E402

verify_pins(('l1_node', 'l1_local'))
l1_select = load_l1('select_lr', 'l1_select_lr')
assert l1_select.TIE_BAND == TIE_BAND and list(l1_select.LRS) == list(LRS)


def main():
    src = Path(sys.argv[1])
    plan = require(PKG / 'validation/dev_plan.json', 'gate G3 (l1b_audit_evals.py --stage dev) first')
    l1_native = read(L1 / 'selection.json')['dev_native']
    table, chosen = {}, {}
    for k in S1_KINDS:
        chosen[k], table[k] = {}, {}
        for d in DOMAINS:
            cands = {}
            for lr in LRS:
                rid = run_id(d, SWEEP_SUBSET, k, lr); p = plan.get(rid, {})
                if 'keys' not in p:
                    table[k].setdefault(d, {})[lr] = dict(status=p.get('skipped', 'not planned')); continue
                m = l1_select.load(src, p['keys'][0], 64)
                if m is None:
                    table[k].setdefault(d, {})[lr] = dict(status='dev evaluation missing'); continue
                row = dict(status='ok', tps=m['mean_request_tps'], tau=m['average_acceptance'], pooled_tps=m['pooled_tps'],
                           cap_hits=m['cap_hits'], x_l1_dev_native=m['mean_request_tps'] / l1_native[d]['tps'])
                table[k].setdefault(d, {})[lr] = row; cands[lr] = row
            chosen[k][d] = l1_select.choose(cands)
            print(f'{k:<16} {d:<10} ' + ' '.join(f"{lr}:{table[k][d][lr].get('tps', float('nan')):.1f}/{table[k][d][lr].get('tau', float('nan')):.2f}"
                                                 for lr in LRS) + f'  -> {chosen[k][d]}')
    write(PKG / 'selection.json', dict(rule=l1_select.__doc__, tie_band=TIE_BAND, chosen=chosen, dev_table=table,
                                      l1_dev_native=l1_native, grid_edge_hits={k: [d for d in DOMAINS if chosen[k][d] in ('3e-5', '1e-3')]
                                                                                for k in S1_KINDS}))


if __name__ == '__main__':
    main()
