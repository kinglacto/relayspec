#!/usr/bin/env python3
"""S1 feature capture for every record of the six E2 training subsets (union of subsets 43 and 44 per target),
through the UNCHANGED canonical 4B capture experiments/paper_expansion_20260919/capture_lora4b.capture_dense()
(original vLLM pooling CaptureQwen3ForCausalLM, live target LoRA, taps 2/10/18/26/34 -> 12,800-wide dense
features, VLLM_BATCH_INVARIANT=1). This is the code path the paper used for every newly collected E2 record.

  python rebuttal/runs/l1_lora_sweep_20261107/s1_capture.py --domain {math,kicad,nanocoder} [--preflight]

Token sequences (no substitution of questions; the order and the per-record length rule are E2's):
  * records E2 reused from the original cohort  -> experiments/eagle_repeats_20260925/tokens/<d>_reused.json.gz
    (exact token IDs, verified 2026-09-25 against the historical EAGLE paired token hashes; SHA-256 pinned)
  * KiCad records newly collected by E2         -> s1/kicad_sources/kicad_subset{43,44}/*.pt (the E2-manifest-order
    token shards built by eagle_repeats build_sources.py, staged from the Turing backup with all 256 SHA-256 checked)
  * math / NanoCoder records newly collected     -> s1/collection/4b_<d>/<paper collection key>/rollouts/ written by
    s1_generate.py (unchanged collector, identical contract key)
Every record is checked against the exact reconstruction of the paper's E2 manifest (data/reference/e2_manifests):
id, prompt-token hash and, for preserved sequences, the exact E2 length. Regenerated sequences report whether their
length equals E2's (audit_s1.py).
--preflight recaptures the three E2 bounded-preflight records (data/reference/paper_preflight_<d>.json) so that
audit_s1.py can compare the captured tensors bit-for-bit with the paper's preflight features.
The pre-processing is collect_missing.capture()'s 4B branch (prefix check, >=2 response tokens) followed by the
same capture_dense() call; the only addition is resume (records whose feature file exists are not recaptured).
"""
import gzip
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1 import (ROOT, X, DOMAINS, PAPER_COLLECTION, REGENERATE, digest, read, sha, write)  # noqa: E402
import common_l1  # noqa: E402
import pinned  # noqa: E402

REF = PKG / 'data/reference'
S1 = PKG / 's1'


def reference_manifest(d, s):
    with gzip.open(REF / f'e2_manifests/4b_{d}_subset{s}.json.gz', 'rt') as fh:
        m = json.load(fh)
    idx = read(REF / 'e2_manifest_index.json')[f'4b_{d}_subset{s}']
    assert digest({k: v for k, v in m.items() if k != 'contract'}) == m['contract'] == idx['contract']
    return m


def kicad_sources():
    out = {}
    import torch
    for s in (43, 44):
        audit = read(REF / f'eagle_stage_kicad_subset{s}.json')
        for name, want in sorted(audit['shard_sha256'].items()):
            p = S1 / f'kicad_sources/kicad_subset{s}/{name}'
            assert sha(p) == want, f'KiCad source shard changed: {p}'
            for r in torch.load(p, weights_only=True, map_location='cpu')['rows']:
                prev = out.setdefault(r['group_id'], r)
                assert prev['full_ids'] == r['full_ids']
    return out


def case_for(d):
    sys.path.insert(0, str(X))
    from evaluate import resolve_case
    return resolve_case(SimpleNamespace(pair=None, size='4b', domain=d, task=None, method='mapped'))


def artifacts(d):
    """The paper collection contract's artifact pins (same files, same absolute node paths), recomputed here."""
    ref = read(REF / 'paper_collection_contracts.json')[d]['full_contract']['artifacts']
    return {p: sha(common_l1.ROOT / p.split('spec_decode/', 1)[1]) for p in ref}


def full_records(d):
    ms = {s: reference_manifest(d, s) for s in (43, 44)}
    with gzip.open(ROOT / f'experiments/eagle_repeats_20260925/tokens/{d}_reused.json.gz', 'rt') as fh:
        reused = json.load(fh)
    kicad = kicad_sources() if d == 'kicad' else {}
    gen = S1 / f'collection/4b_{d}/{PAPER_COLLECTION[d]}/rollouts'
    records, seen, stats = [], set(), dict(reused=0, preserved_new=0, regenerated=0, regenerated_length_equal=0)
    for s in (43, 44):
        for it in ms[s]['items']:
            rid = it['id']
            if rid in seen:
                continue
            seen.add(rid)
            if 'dflash_decay32_20260912/features' in it['path']:
                r = reused[rid]; origin = 'reused'; stats['reused'] += 1
            elif d in REGENERATE:
                g = read(gen / f'{digest(rid)}.json')
                assert g['id'] == rid and g['contract'] == PAPER_COLLECTION[d]
                r = dict(group_id=rid, prompt_token_ids=g['prompt_token_ids'], output_ids=g['output_ids'], full_ids=g['full_ids'])
                origin = 'regenerated'; stats['regenerated'] += 1
            else:
                r = kicad[rid]; origin = 'preserved_new'; stats['preserved_new'] += 1
            p, full = r['prompt_token_ids'], r['full_ids']
            assert r['group_id'] == rid and digest(p) == it['prompt_hash'] and full[:len(p)] == p
            assert full == p + r['output_ids'] and len(r['output_ids']) >= 2
            n = min(len(full), len(p) + 4096)
            if origin == 'regenerated':
                stats['regenerated_length_equal'] += int(n == it['length'])
            else:
                assert n == it['length'], f'preserved sequence length differs from E2: {rid}'
            records.append(dict(id=rid, prompt_token_ids=p, output_ids=r['output_ids'], full_ids=full, origin=origin))
    return records, stats, {f'4b_{d}_subset{s}': ms[s]['contract'] for s in (43, 44)}


def preflight_records(d):
    ref = read(REF / f'paper_preflight_{d}.json')
    rows = sorted(ref['rollouts'].values(), key=lambda r: r['cap'])
    return [dict(id=r['id'], prompt_token_ids=r['prompt_token_ids'], output_ids=r['output_ids'],
                 full_ids=r['prompt_token_ids'] + r['output_ids'], origin='paper_preflight')
            for r in rows if len(r['output_ids']) >= 2]


def contract(d, case, ids, manifests):
    return dict(scope=f'4b_{d}', case=case, record_ids=digest(sorted(ids)), records=len(ids), paper_manifests=manifests,
                token_sources=dict(reused_bundle=pinned.PINNED[f'experiments/eagle_repeats_20260925/tokens/{d}_reused.json.gz'],
                                   kicad_shards=digest({s: read(REF / f'eagle_stage_kicad_subset{s}.json')['shard_sha256'] for s in (43, 44)}) if d == 'kicad' else None,
                                   regenerated_collection_key=PAPER_COLLECTION[d] if d in REGENERATE else None),
                code={'capture_lora4b.py': sha(X / 'capture_lora4b.py'), 'capture_runtime.py': sha(ROOT / 'experiments/dflash_lora_pilot_20260906/capture_runtime.py'),
                      'sampling.py': sha(ROOT / 'experiments/dflash_lora_pilot_20260906/sampling.py'), 's1_capture.py': sha(__file__)},
                artifacts=artifacts(d), response_cap=4096,
                versions={n: importlib.metadata.version(n) for n in ['torch', 'transformers', 'vllm', 'peft']},
                capture_backend='canonical vLLM pooling/live LoRA (capture_lora4b.capture_dense, unchanged)')


def main():
    i = sys.argv.index('--domain'); d = sys.argv[i + 1]; assert d in DOMAINS
    preflight = '--preflight' in sys.argv
    common_l1.guard('s1_preflight_authorized' if preflight else 's1_authorized')
    pinned.verify('capture')
    case = case_for(d)
    full_ids = [it['id'] for s in (43, 44) for it in reference_manifest(d, s)['items']]
    manifests = {f'4b_{d}_subset{s}': reference_manifest(d, s)['contract'] for s in (43, 44)}
    full_contract = contract(d, case, set(full_ids), manifests)
    full_key = digest(full_contract)
    if preflight:
        records, stats = preflight_records(d), dict(paper_preflight=3)
        c = dict(full_contract, preflight=True, record_ids=digest(sorted(r['id'] for r in records)), records=len(records))
        key = digest(c); folder = S1 / f'preflight_capture/4b_{d}/{key}'
        write(folder / 'full_contract.json', full_contract)     # audited and released by audit_s1.py
    else:
        common_l1.require_release(f's1_capture_{d}_release.json', full_key)
        records, stats, _ = full_records(d)
        c, key = full_contract, full_key
        folder = S1 / f'capture/4b_{d}/{key}'
    write(folder / 'contract.json', c)
    for variable, leaf in [('VLLM_CACHE_ROOT', 'vllm'), ('TORCHINDUCTOR_CACHE_DIR', 'inductor'), ('TRITON_CACHE_DIR', 'triton')]:
        os.environ[variable] = str(S1 / 'runtime_cache/capture' / leaf)      # as collect_missing.main()
    pending = [r for r in records if not (folder / 'features' / f"{digest(r['id'])}_target.pt").exists()]
    print(d, 'records', len(records), 'pending', len(pending), stats, flush=True)
    if pending:
        sys.path.insert(0, str(X))
        from capture_lora4b import capture_dense
        capture_dense(f'4b_{d}', case, pending, folder, key)
    write(folder / 'capture_summary.json', dict(complete=True, preflight=preflight, records=len(records), contract=key,
                                                stats=stats, origins={r['id']: r['origin'] for r in records} if not preflight else None,
                                                manual_audit=False, backend='canonical vLLM pooling/live LoRA'))
    print('CAPTURE_COMPLETE', d, key, flush=True)


if __name__ == '__main__':
    main()
