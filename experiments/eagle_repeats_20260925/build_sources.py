#!/usr/bin/env python3
"""CPU staging on the compute node: materialize the exact E2 seed-43/44 training trajectories
(prompt/output/full token IDs, E2 manifest order) as 128 x 32-row shards in the row format that
the unchanged capture_eagle.py reads from dflash_decay32_20260912/features/<d>/*.pt.

Record sources, no substitution:
  * E2 new collection records  -> paper_expansion_20260919/collection/4b_<d>/<contract>/rollouts/<digest(id)>.json
  * E2 reused original records -> tokens/<d>_reused.json.gz (build_token_bundle.py, fully hash-verified)
Each record must match the manifest id / prompt_hash / length. Sequences are cut to the manifest
length min(full, prompt+4096), which is exactly the prefix E2's DFlash fit consumed. No GPU use.
Usage: python build_sources.py --domain math --seed 43 [--check-only]
"""
import argparse, gzip, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / 'experiments/paper_expansion_20260919'
PLAN = json.loads((HERE / 'plan.json').read_text())


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def resolve(p):
    p = str(p)
    for prefix in ('/tmp/yashas.kotre/spec_decode/', '/home/yashas.kotre/spec_decode/'):
        if p.startswith(prefix):
            return ROOT / p[len(prefix):]
    return Path(p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--domain', required=True); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--check-only', action='store_true'); a = ap.parse_args()
    d, s = a.domain, a.seed
    cell = PLAN['subsets'][f'{d}_subset{s}']
    mpath = EXP / 'manifests' / f'4b_{d}_subset{s}.json'
    assert sha(mpath) == cell['manifest_sha256'], 'E2 manifest changed'
    m = json.loads(mpath.read_text())
    assert m['contract'] == digest({k: v for k, v in m.items() if k != 'contract'})
    assert (m['domain'], m['subset_seed'], m['presentations'], m['response_cap']) == (d, s, 4096, 4096)
    bundle = HERE / 'tokens' / f'{d}_reused.json.gz'
    assert sha(bundle) == PLAN['token_bundles'][d], 'token bundle changed'
    with gzip.open(bundle, 'rt') as fh:
        reused = json.load(fh)
    rows, stats = [], dict(new=0, reused=0, truncated=0, response_tokens=0)
    for it in m['items']:
        rid = it['id']
        if 'dflash_decay32_20260912/features' in it['path']:
            r = reused[rid]; stats['reused'] += 1
        else:
            feat = resolve(it['path'])
            assert feat.parent.name == 'features' and feat.name.endswith('_target.pt')
            folder = feat.parent.parent
            assert folder.name == m['collection_contract']
            r = json.loads((folder / 'rollouts' / feat.name.replace('_target.pt', '.json')).read_text())
            assert r['id'] == rid and r['contract'] == m['collection_contract']
            r = dict(group_id=r['id'], prompt_token_ids=r['prompt_token_ids'], output_ids=r['output_ids'], full_ids=r['full_ids'])
            stats['new'] += 1
        p, full = r['prompt_token_ids'], r['full_ids']
        assert r['group_id'] == rid and digest(p) == it['prompt_hash'] and full[:len(p)] == p
        n = it['length']; assert n == min(len(full), len(p) + 4096) and n > len(p) + 1
        if len(full) != n:
            stats['truncated'] += 1
        full = full[:n]; stats['response_tokens'] += n - len(p)
        rows.append(dict(group_id=rid, prompt_token_ids=p, output_ids=full[len(p):], full_ids=full))
    assert len(rows) == 4096 and len({r['group_id'] for r in rows}) == 4096
    assert len({hashlib.sha256(str(r['full_ids']).encode()).hexdigest() for r in rows}) == 4096
    report = dict(domain=d, seed=s, manifest=str(mpath.relative_to(ROOT)), manifest_sha256=cell['manifest_sha256'],
                  manifest_contract=m['contract'], collection_contract=m['collection_contract'],
                  token_bundle_sha256=PLAN['token_bundles'][d], **stats, shards=128, check_only=a.check_only,
                  order='E2 manifest item order; shard k holds items 32k..32k+31')
    if not a.check_only:
        import torch
        out = HERE / 'sources' / f'{d}_subset{s}'; out.mkdir(parents=True, exist_ok=True)
        assert not any(out.glob('*.pt')) or len(list(out.glob('*.pt'))) == 128
        for k in range(128):
            dest = out / f'{k:05d}.pt'
            if dest.exists():
                continue
            torch.save({'rows': rows[32 * k:32 * k + 32], 'domain': d, 'subset_seed': s,
                        'manifest_contract': m['contract']}, dest.with_suffix('.tmp'))
            dest.with_suffix('.tmp').replace(dest)
        report['shard_sha256'] = {f.name: sha(f) for f in sorted(out.glob('*.pt'))}
    dest = HERE / 'audit' / f'stage_{d}_subset{s}.json'; dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'shard_sha256'}))


if __name__ == '__main__':
    sys.exit(main())
