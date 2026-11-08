#!/usr/bin/env python3
"""Build data/reference/ from LOCAL repository records only (CPU, read-only on everything outside this package).

Outputs (each verified against a digest the paper itself recorded; refuses on any mismatch):
  e2_manifests/4b_<d>_subset<s>.json.gz  exact reconstruction of the six E2 fit manifests used by Table 21.
        Rebuilt with bind_selected.py's item rule from: prompt_data/4b_<d>_subset<s>.json (selection order),
        validation/cache_reuse_4b_<d>_approved.json (reused records), the 21-Sep cleanup audits
        (maintenance/cache_cleanup_20260921/node0{8,9}_e2_lora_audit.json.gz: full length of every newly
        collected record) and the target tokenizers. digest(manifest) must equal the manifest_contract stored
        in every E2 fit summary (fits/4b_*/summary.json).
  paper_collection_contracts.json  the three E2 full collection contracts. Rebuilt from the bounded
        preflight contract.json (validation/remote_audit/node09/preflight_collection) with code = sha256 of the
        current collect_missing.py; the digest must equal the released key (validation/collection_4b_*_release.json).
  paper_preflight_<d>.json  the E2 bounded collection preflight: contract, 4 rollouts (token IDs, caps) and
        the SHA-256 of each captured feature tensor (raw BF16 bytes). Used to test token- and tensor-identity of
        the regeneration (audit_s1.py).
  paper_fit_contracts.json  the 30 E2 4B fit contract dicts (manifest, kind, size, pins, implementation, lr,
        epochs, batch, anchors); digest must equal each summary's contract.
  paper_placement.json  Table 21 inputs (results/<d>_architecture_greedy.json) for the replication check.
Usage: python3 prepare_reference.py
"""
import glob
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l1 import ROOT, X, DOMAINS, PAPER_COLLECTION, PAPER_PREFLIGHT_COLLECTION, digest, sha, write  # noqa: E402

OUT = HERE / 'data/reference'
NODE = '/tmp/yashas.kotre/spec_decode/'
TOK = {'math': ROOT / 'model_staging/dflash_qwen3_4b/target', 'kicad': ROOT / 'model_staging/dflash_qwen3_4b/target',
       'nanocoder': ROOT / 'experiments/dflash_nanocoder_20260909/adapter'}
AUDIT = {'math': 'node08', 'nanocoder': 'node08', 'kicad': 'node09'}
PREFLIGHT = X / 'validation/remote_audit/node09/preflight_collection'
CODE_AT_FULL_COLLECTION = sha(X / 'collect_missing.py')


def manifests():
    from transformers import AutoTokenizer
    fits = {}
    for f in X.glob('fits/4b_*/summary.json'):
        s = json.loads(f.read_text()); p = f.parent.name.split('_')
        fits.setdefault((p[1], int(p[2][6:])), set()).add(s['manifest_contract'])
    out = {}
    for d in DOMAINS:
        tok = AutoTokenizer.from_pretrained(TOK[d], local_files_only=True)
        apf = X / f'validation/cache_reuse_4b_{d}_approved.json'
        ap = json.loads(apf.read_text())['approved_records']
        audit = json.load(gzip.open(ROOT / f'maintenance/cache_cleanup_20260921/{AUDIT[d]}_e2_lora_audit.json.gz'))
        full_len = {r['id']: r['shape'][0] for r in audit['rows'] if r['fingerprint'] == PAPER_COLLECTION[d]}
        for seed in (43, 44):
            sel = json.loads((X / f'prompt_data/4b_{d}_subset{seed}.json').read_text())
            items = []
            for p in sel['rows']:
                rid = p['group_id']
                ids = tok.apply_chat_template(p['messages'], tokenize=True, return_dict=False,
                                              add_generation_prompt=True, enable_thinking=False)
                if rid in ap:   # bind_selected: checked[rid] = dict(item, length=n, prompt_hash=digest(ids))
                    item = dict(ap[rid]); assert item['prompt_hash'] == digest(ids)
                    item.update(prompt_hash=digest(ids))
                else:           # new record: dict(id, path=<collection>/features/<digest(id)>_target.pt, row=0)
                    n = min(full_len[rid], len(ids) + 4096)
                    item = dict(id=rid, path=NODE + f'experiments/paper_expansion_20260919/collection/4b_{d}/'
                                f'{PAPER_COLLECTION[d]}/features/{digest(rid)}_target.pt', row=0, length=n, prompt_hash=digest(ids))
                items.append(item)
            m = dict(subset_seed=seed, items=items, selected_prompt_contract=sel['contract'], reuse_audit_sha256=sha(apf),
                     collection_contract=PAPER_COLLECTION[d], response_cap=4096, preflight_only=False, size='4b', domain=d,
                     presentations=4096, unique_examples=4096, initialization_seed=42, shuffle_seed=42, anchor_seed=42)
            m['contract'] = digest(m)
            assert fits[(d, seed)] == {m['contract']}, f'E2 manifest reconstruction failed for {d} {seed}'
            dest = OUT / f'e2_manifests/4b_{d}_subset{seed}.json.gz'; dest.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(dest, 'wt') as fh:
                json.dump(m, fh)
            out[f'4b_{d}_subset{seed}'] = dict(contract=m['contract'], file_sha256=sha(dest),
                                               reused=sum('dflash_decay32' in i['path'] for i in items),
                                               new=sum('collection' in i['path'] for i in items))
            print('manifest', d, seed, m['contract'][:12], 'MATCH', out[f'4b_{d}_subset{seed}'])
    return out


def collection():
    out = {}
    for d in DOMAINS:
        folder = PREFLIGHT / f'4b_{d}' / PAPER_PREFLIGHT_COLLECTION[d]
        c = json.loads((folder / 'contract.json').read_text())
        assert digest(c) == PAPER_PREFLIGHT_COLLECTION[d]
        full = dict(c, code=CODE_AT_FULL_COLLECTION)
        assert digest(full) == PAPER_COLLECTION[d], f'collection contract mismatch {d}'
        out[d] = dict(full_contract=full, full_key=PAPER_COLLECTION[d], preflight_contract=c,
                      preflight_key=PAPER_PREFLIGHT_COLLECTION[d],
                      only_difference='code: preflight collector 6244de94 -> released collector b4284de4 (current file)')
        print('collection', d, PAPER_COLLECTION[d][:12], 'MATCH')
    return out


def preflight():
    import torch
    for d in DOMAINS:
        folder = PREFLIGHT / f'4b_{d}' / PAPER_PREFLIGHT_COLLECTION[d]
        rollouts = {}
        for f in sorted((folder / 'rollouts').glob('*.json')):
            r = json.loads(f.read_text())
            assert r['contract'] == PAPER_PREFLIGHT_COLLECTION[d] and r['full_ids'] == r['prompt_token_ids'] + r['output_ids']
            rollouts[r['id']] = dict(id=r['id'], cap=r['cap'], prompt_token_ids=r['prompt_token_ids'], output_ids=r['output_ids'],
                                     finish_reason=r['finish_reason'], stop_reason=r.get('stop_reason'), file=f.name)
        features = {}
        for f in sorted((folder / 'features').glob('*_target.pt')):
            s = torch.load(f, weights_only=True, map_location='cpu')
            row, h = s['rows'][0], s['features'][0]
            assert h.dtype == torch.bfloat16 and h.shape == (len(row['full_ids']), 12800)
            assert row['full_ids'] == rollouts[row['group_id']]['prompt_token_ids'] + rollouts[row['group_id']]['output_ids']
            features[row['group_id']] = dict(shape=list(h.shape), tensor_sha256=__import__('hashlib').sha256(
                h.contiguous().view(torch.int16).numpy().tobytes()).hexdigest(), file=f.name)
        summary = json.loads((folder / 'capture_summary.json').read_text())
        write(OUT / f'paper_preflight_{d}.json', dict(
            contract=json.loads((folder / 'contract.json').read_text()), key=PAPER_PREFLIGHT_COLLECTION[d],
            rollouts=rollouts, features=features, capture_summary=summary,
            capture_engine=json.loads((folder / 'capture_engine.json').read_text()),
            source=str(folder.relative_to(ROOT))))
        print('preflight', d, len(rollouts), 'rollouts', len(features), 'feature tensors')


def fit_contracts():
    ev = json.loads(next(iter(sorted(X.glob('evaluations/5633da0bec16009be7faa45630bf9dfc4e3951015af3ba18f6cddb150ce23a07/part0.json')))).read_text())['contract']['code']
    local = {p.name: sha(p) for p in sorted(X.glob('*.py'))}
    kicad_impl = dict(ev, **{k: local[k] for k in ('restore_t4_native.py', 'restore_t4_target.py')})
    out = {}
    for f in sorted(X.glob('fits/4b_*/summary.json')):
        s = json.loads(f.read_text()); run = f.parent.name
        size, d, sub, *kind = run.split('_'); kind = '_'.join(kind)
        impl = kicad_impl if d == 'kicad' else ev
        c = dict(manifest=s['manifest_contract'], kind=kind, size=size, pins=s['source_hashes'], implementation=impl,
                 lr=1e-4, epochs=1, batch=8, anchors=32)
        assert digest(c) == s['contract'], f'paper fit contract reconstruction failed {run}'
        out[run] = dict(contract=c, key=s['contract'], trainable_parameters=s['trainable_parameters'],
                        training_seconds=s['training_seconds'], final_loss=s['history'][-1]['loss'])
    print('fit contracts', len(out), 'MATCH')
    return out


def placement():
    out = {}
    for d in DOMAINS:
        j = json.loads((X / f'results/{d}_architecture_greedy.json').read_text())
        out[d] = dict(native_mean_request_tps=j['native']['mean_request_tps'],
                      native_passes=[p['mean_request_tps'] for p in j['native']['passes']],
                      native_tau=[p['average_acceptance'] for p in j['native']['passes']],
                      rows={r['run_id']: dict(speedup=r['speedup_vs_native'], tps=r['mean_request_tps'], tau=r['average_acceptance'],
                                              passes=r['timing_passes'], checkpoint_sha=r['checkpoint_sha'],
                                              params=r['trainable_parameters']) for r in j['rows']})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / 'e2_manifest_index.json', manifests())
    write(OUT / 'paper_collection_contracts.json', collection())
    preflight()
    write(OUT / 'paper_fit_contracts.json', fit_contracts())
    write(OUT / 'paper_placement.json', placement())
    inputs = sorted(list(X.glob('prompt_data/4b_*_subset4?.json')) + list(X.glob('cache_inventory/4b_*_subset4?.json')) +
                    list(X.glob('validation/cache_reuse_4b_*_approved.json')) +
                    list((ROOT / 'maintenance/cache_cleanup_20260921').glob('node0?_e2_lora_audit.json.gz')) +
                    list(X.glob('fits/4b_*/summary.json')))
    write(OUT / 'input_sha256.json', {str(p.relative_to(ROOT)): sha(p) for p in inputs})
    print('REFERENCE_OK')


if __name__ == '__main__':
    main()
