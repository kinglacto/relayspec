#!/usr/bin/env python3
"""Pre-registered learning-rate selection on the 64-prompt DEV split (CPU, local). Writes selection.json.

  python3 select_lr.py <node package copy>

Rule (README section 2.4, fixed before any output existed), applied separately to every (arm, target):
  1. Candidates: the four LRs {3e-5, 1e-4, 3e-4, 1e-3} whose subset-43 fit completed (512 updates, finite) and whose
     export passed the independent export audit, each evaluated once (timing pass 0) on the 64 dev prompts.
  2. Metric: dev mean request TPS (mean over prompts of output tokens / CUDA-synchronized generation seconds;
     experiments/paper_expansion_20260919/aggregate.metrics, unchanged).
  3. Tie band: every candidate with TPS >= (1 - 0.02) x best TPS is tied (timing noise of one pass is 1-3%).
     Among tied candidates the higher pooled acceptance tau (average_acceptance; deterministic under greedy decoding)
     wins; if tau is equal, the higher TPS; if still equal, the smaller LR.
  4. A diverged/failed fit is not retried; it is recorded and excluded. If all four LRs fail, the arm has no
     selected configuration for that target and is reported as such.
Test prompts are never used for selection. The full dev table (all LRs) is written for the appendix.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l1 import X, DOMAINS, ARMS, LRS, SWEEP_SUBSET, TIE_BAND, run_id, read, write  # noqa: E402

sys.path.insert(0, str(X))
from aggregate import metrics  # noqa: E402  (paper metric definitions, unchanged)


PROV = read(HERE / 'data/dev/dev_provenance.json')['domains']


def load(src, key, prompts):
    f = src / 'evaluations' / key / 'part0.json'
    if not f.exists():
        return None
    j = read(f)
    assert j['key'] == key and j['complete'] and not j['preflight'] and j['workers'] == 2 and j['worker'] == 0
    assert len(j['rows']) == prompts
    d = next(x for x in DOMAINS if j['contract']['case']['eval'].endswith(f'data/dev/{x}_dev.json'))
    assert [r['id'] for r in j['rows']] == PROV[d]['dev_ids'], 'dev rows differ from the frozen 64-prompt dev split'
    assert all(r['input_ids'] == PROV[d]['dev_prompt_token_ids'][r['id']] for r in j['rows'])
    return metrics(j['rows'])


def choose(cands):
    if not cands:
        return None
    best = max(c['tps'] for c in cands.values())
    tied = [lr for lr, c in cands.items() if c['tps'] >= (1 - TIE_BAND) * best]
    return sorted(tied, key=lambda lr: (-cands[lr]['tau'], -cands[lr]['tps'], LRS[lr]))[0]


def main():
    src = Path(sys.argv[1])
    plan = read(HERE / 'validation/dev_plan.json')
    prov = PROV
    table, chosen, native = {}, {}, {}
    for d in DOMAINS:
        m = load(src, plan[f'native_{d}_p0']['keys'][0], 64)
        native[d] = dict(tps=m['mean_request_tps'], tau=m['average_acceptance']) if m else None
    for a in ARMS:
        k = a['kind']; chosen[k] = {}; table[k] = {}
        for d in DOMAINS:
            cands = {}
            for lr in LRS:
                rid = run_id(d, SWEEP_SUBSET, k, lr); p = plan.get(rid, {})
                if 'keys' not in p:
                    table[k].setdefault(d, {})[lr] = dict(status=p.get('skipped', 'not planned')); continue
                m = load(src, p['keys'][0], 64)
                if m is None:
                    table[k].setdefault(d, {})[lr] = dict(status='dev evaluation missing'); continue
                row = dict(status='ok', tps=m['mean_request_tps'], tau=m['average_acceptance'], pooled_tps=m['pooled_tps'],
                           cap_hits=m['cap_hits'], x_native=m['mean_request_tps'] / native[d]['tps'] if native[d] else None)
                table[k].setdefault(d, {})[lr] = row; cands[lr] = row
            chosen[k][d] = choose(cands)
            print(f"{a['arm']:<22} {d:<10} " + ' '.join(f"{lr}:{table[k][d][lr].get('tps', float('nan')):.1f}/{table[k][d][lr].get('tau', float('nan')):.2f}"
                                                        for lr in LRS) + f'  -> {chosen[k][d]}')
    write(HERE / 'selection.json', dict(rule=__doc__, tie_band=TIE_BAND, chosen=chosen, dev_table=table, dev_native=native,
                                        dev_file_sha256={d: prov[d]['sha256'] for d in DOMAINS}))


if __name__ == '__main__':
    main()
