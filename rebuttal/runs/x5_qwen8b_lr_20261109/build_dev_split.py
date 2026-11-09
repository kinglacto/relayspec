#!/usr/bin/env python3
"""Pre-registered 64-prompt DEV split for the two Qwen3-8B LoRA targets (CPU, local; writes data/dev/ only). X4's layout:
128 rows interleaved dev/reserve so that the unchanged evaluator's `--workers 2 --worker 0` evaluates exactly the 64 dev
prompts (rows[0::2]); the reserve (rows[1::2]) is never evaluated.
Candidates: rows of the paper's E2 prompt pool (experiments/paper_expansion_20260919/prompt_data/8b_<d>_pool.json, the
pool the training subsets were drawn from) whose group_id AND rendered messages appear in none of: training subsets 43
(the X5 fit data) and 44, the 128 Table-2 test prompts (qwen8b_data/<d>_eval.json), the evaluator's warmup file
(qwen8b_data/<d>_train.json = the paper's original 8B training cohort; the evaluator warms up on its first 2 rows) and
the 8B qualification gate IDs (qwen8b_data/<d>_gate_ids.json). Selection: Random(20261109).sample(sorted(candidates by
group_id), 128); first 64 = dev, next 64 = reserve. Fixed before any X5 output."""
import hashlib, json, random
from pathlib import Path
PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
E2 = ROOT / 'experiments/paper_expansion_20260919/prompt_data'
Q8 = ROOT / 'experiments/dflash_ready_20260913/setup/qwen8b_data'
SEED = 20261109


def key(r):
    return json.dumps(r['messages'], sort_keys=True)


def main():
    prov = {}
    for d in ('math', 'codealpaca'):
        pool = json.loads((E2 / f'8b_{d}_pool.json').read_text())['rows']
        used = []
        for s in (43, 44):
            used += json.loads((E2 / f'8b_{d}_subset{s}.json').read_text())['rows']
        used += json.loads((Q8 / f'{d}_eval.json').read_text())
        used += json.loads((Q8 / f'{d}_train.json').read_text())
        gate = set(json.loads((Q8 / f'{d}_gate_ids.json').read_text()))
        gids, msgs = {r['group_id'] for r in used} | gate, {key(r) for r in used}
        seen, cands = set(), []
        for r in sorted(pool, key=lambda r: r['group_id']):
            if r['group_id'] in gids or key(r) in msgs or key(r) in seen:
                continue
            seen.add(key(r)); cands.append(r)
        pick = random.Random(SEED).sample(cands, 128)
        dev, reserve = pick[:64], pick[64:]
        rows = [x for pair in zip(dev, reserve) for x in pair]
        assert [r['group_id'] for r in rows[0::2]] == [r['group_id'] for r in dev]
        out = PKG / 'data/dev' / f'8b_{d}_dev.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            raise SystemExit(f'{out} exists; the dev split is never rewritten')
        out.write_text(json.dumps(rows, indent=1) + '\n')
        prov[d] = dict(pool_rows=len(pool), excluded_group_ids=len(gids), excluded_messages=len(msgs), candidates=len(cands),
                       seed=SEED, dev_group_ids=[r['group_id'] for r in dev], file_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
        print(d, 'pool', len(pool), 'candidates', len(cands), '-> dev 64 + reserve 64', prov[d]['file_sha256'][:12])
    (PKG / 'data/dev/dev_provenance.json').write_text(json.dumps(prov, indent=1) + '\n')


if __name__ == '__main__':
    main()
