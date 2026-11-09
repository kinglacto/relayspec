#!/usr/bin/env python3
"""Pre-registered 64-prompt DEV split for the two E9 targets (CPU, local; writes data/dev/ only). Same layout as L1's:
128 rows interleaved dev/reserve so that the unchanged evaluator's `--workers 2 --worker 0` evaluates exactly the 64 dev
prompts (rows[0::2]); the reserve (rows[1::2]) is never evaluated.
Candidates: rows of E9's prompt pool (sources/prompt_build/4b_<d>_pool.json, the pool the training subsets were drawn
from) whose group_id AND rendered messages appear in none of: training subsets 43 and 44, the 128 test prompts, the 8
warmup prompts. Selection: Random(20261109).sample(sorted(candidates by group_id), 128); first 64 = dev, next 64 = reserve.
Fixed before any X4 output."""
import hashlib, json, random
from pathlib import Path
PKG = Path(__file__).resolve().parent
E9 = PKG.parent / 'e9_new_targets_20261107'
SEED = 20261109


def key(r):
    return json.dumps(r['messages'], sort_keys=True)


def main():
    prov = {}
    for d in ('nacha', 'medical'):
        pool = json.loads((E9 / f'sources/prompt_build/4b_{d}_pool.json').read_text())['rows']
        used = []
        for s in (43, 44):
            used += json.loads((E9 / f'data/prompt_data/4b_{d}_subset{s}.json').read_text())['rows']
        used += json.loads((E9 / f'data/eval/4b_{d}_eval.json').read_text())
        used += json.loads((E9 / f'data/eval/4b_{d}_warmup.json').read_text())
        gids, msgs = {r['group_id'] for r in used}, {key(r) for r in used}
        seen, cands = set(), []
        for r in sorted(pool, key=lambda r: r['group_id']):
            if r['group_id'] in gids or key(r) in msgs or key(r) in seen:
                continue
            seen.add(key(r)); cands.append(r)
        pick = random.Random(SEED).sample(cands, 128)
        dev, reserve = pick[:64], pick[64:]
        rows = [x for pair in zip(dev, reserve) for x in pair]
        assert [r['group_id'] for r in rows[0::2]] == [r['group_id'] for r in dev]
        out = PKG / 'data/dev' / f'4b_{d}_dev.json'
        out.write_text(json.dumps(rows, indent=1) + '\n')
        prov[d] = dict(pool_rows=len(pool), excluded_group_ids=len(gids), candidates=len(cands), seed=SEED,
                       dev_group_ids=[r['group_id'] for r in dev], file_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
        print(d, 'pool', len(pool), 'candidates', len(cands), '-> dev 64 + reserve 64', prov[d]['file_sha256'][:12])
    (PKG / 'data/dev/dev_provenance.json').write_text(json.dumps(prov, indent=1) + '\n')


if __name__ == '__main__':
    main()
