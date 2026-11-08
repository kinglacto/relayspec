#!/usr/bin/env python3
"""E2b gate G2 (machine part): audit the bounded 2-update fit preflight. CPU only (<= 2 CPUs, no GPU).

Checks mirrored line by line from the ORIGINAL experiments/dflash_matched_domain_t2_t4_20260923/audit_fit_eval_preflight.py
::audit_fit (that function derives the pair-config path from HERE.parent, so it cannot be called with HERE rebound to
this package; the checks and the output record are identical):
  summary complete + preflight + 2 updates + >= 1 history row + finite losses; export keys == {fc.weight} with shape
  (4096, 5*2560); interface maps (5, 4096, 2560) finite; manifest 16,384 unique ids disjoint from the 128 heldout ids.
E2b additions (gates):
  manifest_matches_paper   manifest with its output root replaced by the paper's == the reconstructed paper T2 manifest
                           (digest 63d6d559..., verified through the E3 contract): same ids, order, fields, qualification,
                           and collection contract 61575f88...
  contract_recomputed      fit_cross contract formula on this manifest == summary.contract (paper sources, config, interfaces)
  fresh_disjoint           fitting prompts share no text / ids with the fresh CodeAlpaca and LiveCodeBench cohorts
Informational: full-collection summaries; rollout statistics; sum of selected 25% positions over the 16,384 rollouts vs the
paper's 1,447,062 (identical response lengths give an identical count).
Output: <src>/validation/T2_codealpaca_fit_machine_audit.json  (exit 1 if the gate fails)
Usage: e2b_audit_fit.py [--src <package dir>] [--skip-rollouts]
"""
import argparse
import math
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2b_common import (BASE, OLD, PAPER_COLLECTION_CONTRACT, PAPER_FIT_CONTRACT, PAPER_MANIFEST_DIGEST, PAPER_SELECTED_POSITIONS,  # noqa: E402
                        PKG, ROOT, RUN_ID, digest, fit_contract, load_original, read, rebase_to_paper, write)


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def original_checks(src):
    import torch
    from safetensors import safe_open
    root = src / 'preflight' / RUN_ID
    summary = read(root / 'summary.json')
    if not (summary.get('complete') and summary.get('preflight') and summary.get('updates') == 2 and len(summary.get('history', [])) >= 1):
        raise RuntimeError('Fit preflight summary is incomplete')
    if not all(math.isfinite(row['loss']) for row in summary['history']):
        raise RuntimeError('Nonfinite fit-preflight loss')
    config = read(OLD / 'configs/T2.json')
    expected = (config['source_width_expected'], 5 * config['target_width_expected'])
    with safe_open(root / 'export/overrides.safetensors', framework='pt', device='cpu') as handle:
        if set(handle.keys()) != {'fc.weight'}:
            raise RuntimeError('Unexpected export keys')
        shape = tuple(handle.get_slice('fc.weight').get_shape())
    if shape != expected:
        raise RuntimeError(f'Export shape {shape} != {expected}')
    maps = torch.load(root / 'interface.pt', weights_only=True, map_location='cpu')['maps']
    expected_maps = (5, config['source_width_expected'], config['target_width_expected'])
    if tuple(maps.shape) != expected_maps or not torch.isfinite(maps).all():
        raise RuntimeError('Invalid learned-map tensor')
    manifest = read(src / 'manifests/T2_matched_codealpaca.json')
    train_ids = {row['id'] for row in manifest['items']}
    heldout = {row['id'] for row in read(BASE / 'data/frozen/codealpaca_confirmation.json')['rows']}
    if len(train_ids) != 16_384 or train_ids & heldout:
        raise RuntimeError('Training manifest count/disjointness failure')
    return summary, manifest, dict(passed=True, stage='fit', pair='T2', domain='codealpaca', contract=summary['contract'],
                                   updates=2, export_shape=list(shape), map_shape=list(maps.shape),
                                   training_records=len(train_ids), heldout_overlap=0, manual_audit=False)


def rollout_statistics(src, key):
    folder = src / 'pair_collection/T2/codealpaca' / key
    files = sorted((folder / 'rollouts').glob('*.json')) if (folder / 'rollouts').is_dir() else []
    if len(files) != 16_384:
        return dict(available=False, rollout_files=len(files))
    sampling = load_original(ROOT / 'experiments/dflash_mse25_20260914/sampling.py', 'e2b_quarter_sampling')
    historical = load_original(OLD / 'common.py', 'e2b_historical_feature_contract')
    finish, positions, output_tokens, cap_hits = {}, 0, 0, 0
    for f in files:
        r = read(f)
        full, pre = r['full_ids'], len(r['prompt_token_ids'])
        positions += len(sampling.select_positions(historical.digest(full), pre, len(full), 'prompt_response'))
        output_tokens += len(r['output_ids']); cap_hits += len(r['output_ids']) == 4096
        finish[r['finish_reason']] = finish.get(r['finish_reason'], 0) + 1
    return dict(available=True, records=len(files), finish_reasons=finish, cap_hits=cap_hits, output_tokens=output_tokens,
                selected_positions=positions, paper_selected_positions=PAPER_SELECTED_POSITIONS,
                selected_positions_equal_paper=positions == PAPER_SELECTED_POSITIONS,
                generation_summary=read(folder / 'generation_summary.json'), capture_summary=read(folder / 'capture_summary.json'))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--src', default=str(PKG)); ap.add_argument('--skip-rollouts', action='store_true')
    a = ap.parse_args(); src = Path(a.src).resolve()
    summary, manifest, result = original_checks(src)
    rebased = digest(rebase_to_paper(manifest))
    recomputed = fit_contract(manifest)
    train = {r['id']: r for r in read(BASE / 'data/frozen/codealpaca_train.json')['rows']}
    text = {norm(train[i]['messages'][0]['content']) for i in (row['id'] for row in manifest['items'])}
    fresh_ca = read(PKG / 'fresh_matched/data/frozen/codealpaca_confirmation.json')['rows']
    fresh_lcb = read(PKG / 'fresh/qwen/code_fresh.json')
    fresh_overlap = sum(r['id'] in train for r in fresh_ca) + sum(norm(r['messages'][0]['content']) in text for r in fresh_ca + fresh_lcb)
    checks = dict(manifest_rebased_digest=rebased, paper_manifest_digest=PAPER_MANIFEST_DIGEST,
                  manifest_matches_paper=rebased == PAPER_MANIFEST_DIGEST,
                  collection_contract=manifest.get('collection_contract'),
                  collection_contract_is_paper=manifest.get('collection_contract') == PAPER_COLLECTION_CONTRACT,
                  contract_recomputed=recomputed, contract_recomputed_matches_summary=recomputed == summary['contract'],
                  paper_fit_contract=PAPER_FIT_CONTRACT,
                  contract_difference_from_paper='manifest.items[*].target_path/source_path output root only' if rebased == PAPER_MANIFEST_DIGEST else 'UNEXPECTED',
                  fresh_overlap=fresh_overlap, fresh_disjoint=fresh_overlap == 0,
                  first_logged_loss=summary['history'][0]['loss'])
    if not a.skip_rollouts:
        checks['rollouts'] = rollout_statistics(src, manifest['collection_contract'])
    gate = checks['manifest_matches_paper'] and checks['contract_recomputed_matches_summary'] and checks['fresh_disjoint']
    result['passed'] = bool(result['passed'] and gate)
    result['issues'] = [] if gate else [k for k in ('manifest_matches_paper', 'contract_recomputed_matches_summary', 'fresh_disjoint') if not checks[k]]
    result['e2b_checks'] = checks
    out = src / 'validation/T2_codealpaca_fit_machine_audit.json'
    write(out, result)
    print({k: v for k, v in checks.items() if k != 'rollouts'})
    if 'rollouts' in checks:
        print({k: v for k, v in checks['rollouts'].items() if k not in ('generation_summary', 'capture_summary')})
    print(out)
    if not result['passed']:
        raise SystemExit('G2 machine audit FAILED')
    print('G2_MACHINE_AUDIT_PASSED')


if __name__ == '__main__':
    main()
