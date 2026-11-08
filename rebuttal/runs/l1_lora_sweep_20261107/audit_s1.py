#!/usr/bin/env python3
"""S1 gates (CPU, local): audit the node outputs fetched read-only, then stage the next releases.

  python3 audit_s1.py --stage preflight <node package copy> [--accept-divergence "<written justification>"]
  python3 audit_s1.py --stage full <node package copy>

<node package copy> = rsync of /tmp/yashas.kotre/spec_decode/rebuttal/runs/l1_lora_sweep_20261107 WITHOUT feature
tensors except s1/preflight_capture (README section 6 lists the rsync filters).

preflight gate (hard, all must hold):
  * generation (math, NanoCoder): the regenerated preflight contract equals the paper's E2 preflight contract except
    `code` (6244de94 -> b4284de4) and its digest equals the paper's RELEASED full collection key -- i.e. the unchanged
    collector computed the identical E2 collection contract from the staged inputs;
  * capture (3 targets): the would-be full capture contract pins exactly the paper collection contract's artifact
    hashes (target, adapter, tokenizer, draft config, dflash/model.py, capture_runtime.py, sampling.py,
    capture_lora4b.py) and library versions (torch 2.13.0+cu129, transformers 5.16.1, vllm 0.28.0+cu129, peft 0.20.0);
  expected (release refused unless --accept-divergence is given with a reason, which is recorded):
  * the 4 regenerated preflight rollouts are token-identical to the paper's preflight rollouts;
  * the 3 recaptured preflight feature tensors are bit-identical to the paper's preflight tensors.
  Releases: validation/collection_4b_{math,nanocoder}_<key>_release.json, validation/s1_capture_<d>_release.json.
full gate: rollout count/contract, capture completeness, manifests (order/IDs/prompt hashes = paper E2 manifests),
  PCA files; reports the fraction of regenerated records whose E2 length is reproduced; stages validation/pca_sha256.json
  and validation/s1_receipt.json.
"""
import argparse
import datetime
import gzip
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l1 import (ROOT, DOMAINS, REGENERATE, PAPER_COLLECTION, digest, read, sha, write)  # noqa: E402
import pinned  # noqa: E402

REF = HERE / 'data/reference'
PAPER_PF = ROOT / 'experiments/paper_expansion_20260919/validation/remote_audit/node09/preflight_collection'


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def release(name, contract, review, **extra):
    write(HERE / 'validation' / name, dict(passed=True, manual_audit=True, contract=contract, timestamp=now(), review=review, **extra))


def tensor_sha(h):
    import torch
    return hashlib.sha256(h.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()


def preflight(src, accept):
    import torch
    report, ok, divergent, releases = {}, True, [], []
    paper_cc = read(REF / 'paper_collection_contracts.json')
    for d in REGENERATE:
        r = report.setdefault(f'generate_{d}', dict(problems=[]))
        folders = sorted((src / f's1/preflight_collection/4b_{d}').glob('*/contract.json'))
        if len(folders) != 1:
            r['problems'].append(f'{len(folders)} preflight folders'); ok = False; continue
        c = read(folders[0]); key = folders[0].parent.name
        ref = read(REF / f'paper_preflight_{d}.json')
        diff = sorted(k for k in set(c) | set(ref['contract']) if c.get(k) != ref['contract'].get(k))
        r.update(key=key, contract_diff_vs_paper_preflight=diff, paper_full_key=PAPER_COLLECTION[d])
        if digest(c) != key or key != PAPER_COLLECTION[d] or diff != ['code'] or c['code'] != pinned.PINNED['experiments/paper_expansion_20260919/collect_missing.py']:
            r['problems'].append('collection contract differs from the paper E2 contract'); ok = False
        same, rows = 0, []
        for f in sorted((folders[0].parent / 'rollouts').glob('*.json')):
            g = read(f); p = ref['rollouts'].get(g['id'])
            eq = p is not None and g['prompt_token_ids'] == p['prompt_token_ids'] and g['cap'] == p['cap'] and g['output_ids'] == p['output_ids'] \
                and g['finish_reason'] == p['finish_reason']
            same += int(eq)
            rows.append(dict(id=g['id'], cap=g['cap'], tokens=len(g['output_ids']), paper_tokens=len(p['output_ids']) if p else None, identical=eq))
        r.update(rollouts=rows, token_identical=same)
        if len(rows) != 4:
            r['problems'].append(f'{len(rows)} rollouts'); ok = False
        if same != 4:
            divergent.append(f'generation {d}: {same}/4 token-identical')
        releases.append((f'collection_4b_{d}_{key}_release.json', key,
                         f'S1 regeneration {d}: unchanged collect_missing.py (b4284de4) computes the paper E2 contract key; '
                         f'bounded preflight {same}/4 rollouts token-identical to the paper preflight.', dict(scope=f'4b_{d}', stages=['generate'])))
    for d in DOMAINS:
        r = report.setdefault(f'capture_{d}', dict(problems=[]))
        folders = sorted((src / f's1/preflight_capture/4b_{d}').glob('*/capture_summary.json'))
        if len(folders) != 1:
            r['problems'].append(f'{len(folders)} capture preflight folders'); ok = False; continue
        folder = folders[0].parent; summary = read(folders[0])
        full = read(folder / 'full_contract.json')
        ref = read(REF / f'paper_preflight_{d}.json')
        paper = paper_cc[d]['full_contract']
        checks = dict(complete=summary['complete'] and summary['preflight'],
                      artifacts_equal_paper=full['artifacts'] == paper['artifacts'],
                      versions_equal_paper=full['versions'] == paper['versions'],
                      capture_code_equal_pins=full['code']['capture_lora4b.py'] == paper['artifacts']['/tmp/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/capture_lora4b.py']
                      and full['code']['capture_runtime.py'] == pinned.PINNED['experiments/dflash_lora_pilot_20260906/capture_runtime.py']
                      and full['code']['sampling.py'] == pinned.PINNED['experiments/dflash_lora_pilot_20260906/sampling.py'],
                      case_equal_paper=full['case'] == paper['case'],
                      records_equal_e2_union=full['record_ids'] == digest(sorted({it['id'] for s in (43, 44) for it in json.load(gzip.open(REF / f'e2_manifests/4b_{d}_subset{s}.json.gz', 'rt'))['items']})))
        r['checks'] = checks
        if not all(checks.values()):
            r['problems'].append('capture contract differs from the paper collection contract'); ok = False
        tensors, same = [], 0
        for f in sorted((folder / 'features').glob('*_target.pt')):
            s = torch.load(f, weights_only=True, map_location='cpu'); row, h = s['rows'][0], s['features'][0]
            want = ref['features'].get(row['group_id'])
            eq = want is not None and list(h.shape) == want['shape'] and tensor_sha(h) == want['tensor_sha256']
            item = dict(id=row['group_id'], shape=list(h.shape), bit_identical=eq)
            if not eq and want is not None:
                paper_h = torch.load(PAPER_PF / f'4b_{d}' / ref['key'] / 'features' / want['file'], weights_only=True, map_location='cpu')['features'][0]
                if paper_h.shape == h.shape:
                    item['max_abs_diff'] = float((paper_h.float() - h.float()).abs().max())
            same += int(eq); tensors.append(item)
        r.update(tensors=tensors, bit_identical=same)
        if len(tensors) != 3:
            r['problems'].append(f'{len(tensors)} tensors'); ok = False
        if same != 3:
            divergent.append(f'capture {d}: {same}/3 bit-identical')
        releases.append((f's1_capture_{d}_release.json', digest(full),
                         f'S1 capture {d}: artifacts/versions/capture code equal the paper E2 collection contract; preflight '
                         f'{same}/3 tensors bit-identical to the paper preflight capture.', {}))
    passed = ok and (not divergent or bool(accept))
    out = dict(stage='preflight', passed=passed, hard_checks_passed=ok, divergences=divergent, accepted_divergence=accept,
               report=report, timestamp=now())
    write(HERE / 'audit/s1_preflight_audit.json', out)
    if passed:
        for name, key, review, extra in releases:
            release(name, key, review + (f' Accepted divergence: {accept}' if divergent else ''), **extra)
    print(json.dumps({k: v for k, v in out.items() if k != 'report'}, indent=1))
    for k, v in report.items():
        print(k, v.get('problems'), {x: v[x] for x in ('token_identical', 'bit_identical') if x in v})
    print('RELEASED' if passed else 'NOT RELEASED')


def full(src):
    import torch  # noqa: F401
    report, ok = {}, True
    for d in DOMAINS:
        r = report.setdefault(d, dict(problems=[]))
        if d in REGENERATE:
            folder = src / f's1/collection/4b_{d}/{PAPER_COLLECTION[d]}'
            c = read(folder / 'contract.json'); assert digest(c) == PAPER_COLLECTION[d]
            files = sorted((folder / 'rollouts').glob('*.json'))
            r['rollouts'] = len(files)
            if len(files) != len(c['missing_ids']):
                r['problems'].append(f"{len(files)} rollouts for {len(c['missing_ids'])} missing IDs"); ok = False
            bad = [f.name for f in files if read(f)['contract'] != PAPER_COLLECTION[d]]
            if bad:
                r['problems'].append(f'{len(bad)} rollouts with another contract'); ok = False
        caps = sorted((src / f's1/capture/4b_{d}').glob('*/capture_summary.json'))
        if len(caps) != 1:
            r['problems'].append(f'{len(caps)} capture folders'); ok = False; continue
        cs = read(caps[0]); r['capture'] = dict(records=cs['records'], stats=cs['stats'], contract=cs['contract'])
        rel = read(HERE / f'validation/s1_capture_{d}_release.json')
        if not cs['complete'] or cs['preflight'] or cs['contract'] != rel['contract']:
            r['problems'].append('capture incomplete or not the released contract'); ok = False
        if d in REGENERATE:
            st = cs['stats']; r['regenerated_length_equal_fraction'] = st['regenerated_length_equal'] / max(1, st['regenerated'])
        bind = read(src / f'validation/s1_bind_{d}.json'); r['bind'] = bind
        for s in (43, 44):
            m = read(src / f'manifests/4b_{d}_subset{s}.json')
            ref = json.load(gzip.open(REF / f'e2_manifests/4b_{d}_subset{s}.json.gz', 'rt'))
            if digest({k: v for k, v in m.items() if k != 'contract'}) != m['contract'] or \
                    [i['id'] for i in m['items']] != [i['id'] for i in ref['items']] or \
                    [i['prompt_hash'] for i in m['items']] != [i['prompt_hash'] for i in ref['items']] or \
                    m['collection_contract'] != cs['contract'] or m['paper_manifest_contract'] != ref['contract']:
                r['problems'].append(f'manifest subset {s} inconsistent'); ok = False
            r[f'manifest_{s}'] = dict(contract=m['contract'], length_equal_to_paper=sum(a['length'] == b['length'] for a, b in zip(m['items'], ref['items'])))
            if d not in REGENERATE and r[f'manifest_{s}']['length_equal_to_paper'] != 4096:
                r['problems'].append('preserved sequences changed length'); ok = False
    pca = {}
    for d in DOMAINS:
        p = src / f's1/pca_root/setup/{d}_pca.pt'; v = src / f's1/pca_root/validation/{d}_pca.json'
        if not p.exists() or not v.exists() or read(v)['samples'] != 12288:
            report[d]['problems'].append('PCA basis missing or wrong sample count'); ok = False; continue
        pca[f'l1/pca/{d}_pca.pt'] = sha(p); report[d]['pca'] = dict(sha256=pca[f'l1/pca/{d}_pca.pt'], **{k: read(v)[k] for k in ('samples', 'orthogonality_error')})
    out = dict(stage='full', passed=ok, report=report, timestamp=now())
    write(HERE / 'audit/s1_full_audit.json', out)
    if ok:
        write(HERE / 'validation/pca_sha256.json', pca)
        write(HERE / 'validation/s1_receipt.json', dict(passed=True, manual_audit=True, timestamp=now(),
                                                       manifests={f'4b_{d}_subset{s}': report[d][f'manifest_{s}']['contract'] for d in DOMAINS for s in (43, 44)},
                                                       pca=pca))
    for d in DOMAINS:
        print(d, report[d]['problems'], report[d].get('regenerated_length_equal_fraction'),
              {s: report[d].get(f'manifest_{s}', {}).get('length_equal_to_paper') for s in (43, 44)})
    print('S1 COMPLETE' if ok else 'S1 NOT COMPLETE')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'full'], required=True)
    ap.add_argument('src'); ap.add_argument('--accept-divergence')
    a = ap.parse_args()
    (preflight(Path(a.src), a.accept_divergence) if a.stage == 'preflight' else full(Path(a.src)))


if __name__ == '__main__':
    main()
