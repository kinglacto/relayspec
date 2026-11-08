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

Amendment A3 (2026-11-08, user-approved; README):  python3 select_lr.py --a3 <node package copy>  -> selection_a3.json
  For each of the six A3 arms x three targets, the A3 dev campaign measured, in the same campaign (case.l1_campaign =
  'a3', one pass on the same 64 dev prompts), the incumbent LR of selection.json (its existing subset-43 export,
  re-measured) and the new 3e-3 subset-43 fit. choose() is applied, unchanged, to these two candidates; the incumbent
  stays unless 3e-3 wins under the rule. A 3e-3 fit that stopped on a non-finite loss (or failed its export audit) is
  excluded and reported as that cell's 3e-3 result; the incumbent then stays. selection.json is not modified.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l1 import X, DOMAINS, ARMS, LRS, ALL_LRS, A3_KINDS, A3_CAMPAIGN, SWEEP_SUBSET, TIE_BAND, run_id, read, write  # noqa: E402

sys.path.insert(0, str(X))
from aggregate import metrics  # noqa: E402  (paper metric definitions, unchanged)


PROV = read(HERE / 'data/dev/dev_provenance.json')['domains']


def load(src, key, prompts, campaign=None):
    f = src / 'evaluations' / key / 'part0.json'
    if not f.exists():
        return None
    j = read(f)
    assert j['key'] == key and j['complete'] and not j['preflight'] and j['workers'] == 2 and j['worker'] == 0
    assert j['contract']['case'].get('l1_campaign') == campaign, 'evaluation from another campaign'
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
    return sorted(tied, key=lambda lr: (-cands[lr]['tau'], -cands[lr]['tps'], ALL_LRS[lr]))[0]


def a3_decide(incumbent, rows):
    """Amendment A3, one (arm, target): the unchanged rule over {re-measured incumbent, 3e-3}. rows: {lr: row}; only
    rows with status 'ok' are candidates (a diverged/failed 3e-3 fit is excluded, so the incumbent stays)."""
    cands = {lr: r for lr, r in rows.items() if r.get('status') == 'ok'}
    if incumbent not in cands:
        raise SystemExit(f'A3 dev re-measurement of the incumbent {incumbent} is missing: resume it (infrastructure), do not skip')
    return choose(cands)


def fit_status(src, rid):
    """Last logged fit step (progress.json is written every 10 updates) for a fit without a usable export."""
    f = src / 'fits' / rid / 'progress.json'
    out = dict(summary_exists=(src / 'fits' / rid / 'summary.json').exists())
    if f.exists():
        r = read(f); out.update(last_logged_step=r['step'], last_logged_loss=r['loss'])
    return out


def main_a3(src):
    plan = read(HERE / 'validation/a3_dev_plan.json')
    sel = read(HERE / 'selection.json'); chosen = sel['chosen']
    native, table, extended, changed = {}, {}, {k: dict(v) for k, v in chosen.items()}, []
    for d in DOMAINS:
        m = load(src, plan[f'native_{d}_p0']['keys'][0], 64, A3_CAMPAIGN)
        native[d] = dict(tps=m['mean_request_tps'], tau=m['average_acceptance']) if m else None
    for k in A3_KINDS:
        table[k] = {}
        for d in DOMAINS:
            inc = chosen[k][d]; rows = {}
            for lr in (inc, '3e-3'):
                rid = run_id(d, SWEEP_SUBSET, k, lr); p = plan.get(rid, {})
                if 'keys' not in p:
                    rows[lr] = dict(status=p.get('skipped', 'not planned'), run=rid, **fit_status(src, rid)); continue
                part = src / 'evaluations' / p['keys'][0] / 'part0.json'
                if part.exists() and not read(part)['complete']:
                    # A3 operational note (2026-11-08): an evaluation stopped by its job time limit is a failed
                    # candidate (rule step 4), like a missing one; its partial rows are recorded, not used.
                    j = read(part); pm = metrics(j['rows']) if j['rows'] else {}
                    rows[lr] = dict(status='dev evaluation incomplete (job time limit)', run=rid, prompts_done=len(j['rows']),
                                    partial_tps=pm.get('mean_request_tps'), partial_tau=pm.get('average_acceptance')); continue
                m = load(src, p['keys'][0], 64, A3_CAMPAIGN)
                if m is None:
                    rows[lr] = dict(status='dev evaluation missing', run=rid); continue
                rows[lr] = dict(status='ok', run=rid, tps=m['mean_request_tps'], tau=m['average_acceptance'], pooled_tps=m['pooled_tps'],
                                cap_hits=m['cap_hits'], x_native=m['mean_request_tps'] / native[d]['tps'] if native[d] else None)
            new = a3_decide(inc, rows)
            table[k][d] = dict(incumbent=inc, rows=rows, selected=new, changed=new != inc)
            extended[k][d] = new
            if new != inc:
                changed.append([k, d])
            print(f"A3 {k:<14} {d:<10} " + ' '.join(f"{lr}:{r.get('tps', float('nan')):.1f}/{r.get('tau', float('nan')):.2f}"
                                                   + ('' if r['status'] == 'ok' else f"({r['status']})") for lr, r in rows.items())
                  + f"  -> {new}{'  CHANGED' if new != inc else ''}")
    write(HERE / 'selection_a3.json', dict(rule=__doc__, tie_band=TIE_BAND, a3_kinds=A3_KINDS, chosen_original=chosen,
                                           chosen_extended=extended, changed=changed, dev_table_a3=table, dev_native_a3=native,
                                           dev_table_original={k: sel['dev_table'][k] for k in A3_KINDS},
                                           dev_file_sha256=sel['dev_file_sha256']))
    print(len(changed), 'changed cells:', changed)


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
    if sys.argv[1] == '--a3':
        main_a3(Path(sys.argv[2]))
    else:
        main()
