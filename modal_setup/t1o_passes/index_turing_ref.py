#!/usr/bin/env python3
"""Index the Turing T1o per-run JSONs (copied read-only from node08/node09 scratch into turing_ref/) for the 4 E5-table
arms + native, by tag '<arm>|<task>'.

Writes:
  ref/ref_runs.json       tag -> pass -> {key, file, job_id, gpu, mean_tps, tau, output_tokens, cap_hits, out_sha{id: sha}}
  ref/ref_contracts.json  tag -> pass-0 contract (used by the Modal gate; shipped in the code tar)
Arm identity = checkpoint_sha vs validation/fit_<arm>_receipt.json export_sha256 (as T1o aggregate.py); task = case eval
file vs configs/T1.json eval (confirmation cohort only). Metrics = T1o aggregate.py run_metrics (mean request TPS;
pooled tau incl. bonus token).
"""
import hashlib, json, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PKG = REPO / 'rebuttal/runs/t1_objectives_20261107'
ARMS = ('e10_mse25_lr1e-3', 'e5_hybrid_l0.1', 'e5_hybrid_l1', 'e10_auf_lr1e-3')
TASKS = ('math', 'gsm', 'code', 'chat')
SRC = HERE / 'turing_ref'


def out_sha(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]


def main():
    shas = {json.loads((PKG / f'validation/fit_{a}_receipt.json').read_text())['export_sha256']: a for a in ARMS}
    conf = json.loads((REPO / 'experiments/dflash_phase2_20260913/configs/T1.json').read_text())['eval']
    runs, contracts = {}, {}
    for f in sorted(SRC.glob('node0*/evaluations/*/part0.json')):
        j = json.loads(f.read_text())
        if j.get('preflight') or not j.get('complete') or j.get('workers') != 1:
            continue
        c = j['contract']
        if c['case'].get('pair') != 'T1' or c['case'].get('cohort'):
            continue
        task = next((t for t in TASKS if c['case']['eval'] == conf[t]), None)
        arm = 'native' if c['method'] == 'native' else shas.get(c['checkpoint_sha'])
        if task is None or arm is None:
            continue
        rows = j['rows']
        assert len(rows) == 128, f
        acc = [x for r in rows for x in r['acceptance_lengths']]
        tag, r = f'{arm}|{task}', c['timing_pass']
        assert r not in runs.get(tag, {}), (tag, r, f)
        runs.setdefault(tag, {})[r] = dict(
            key=j['key'], file=str(f.relative_to(SRC)), job_id=j.get('job_id'), gpu=j.get('gpu_name'),
            mean_tps=statistics.mean(len(x['output_ids']) / x['seconds'] for x in rows), tau=sum(acc) / len(acc),
            output_tokens=sum(len(x['output_ids']) for x in rows), gen_seconds=sum(x['seconds'] for x in rows),
            cap_hits=sum(x['finish_reason'] == 'length' for x in rows), out_sha={x['id']: out_sha(x['output_ids']) for x in rows})
        if r == 0:
            contracts[tag] = c
    want = [f'{a}|{t}' for a in ('native',) + ARMS for t in TASKS]
    missing = [t for t in want if 0 not in runs.get(t, {})]
    (HERE / 'ref').mkdir(exist_ok=True)
    (HERE / 'ref/ref_runs.json').write_text(json.dumps(runs, indent=1, sort_keys=True) + '\n')
    (HERE / 'ref/ref_contracts.json').write_text(json.dumps(contracts, indent=1, sort_keys=True) + '\n')
    for t in want:
        for r, v in sorted(runs.get(t, {}).items()):
            print(f"{t:24s} p{r} tau {v['tau']:.6f} tps {v['mean_tps']:.3f} gen_s {v['gen_seconds']:.0f} job {v['job_id']} {v['gpu']} {v['file'][:6]}")
    print('missing pass-0 tags:', missing or 'none')


if __name__ == '__main__':
    main()
