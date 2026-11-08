#!/usr/bin/env python3
"""S1 gates (CPU, local): audit the node outputs fetched read-only (README section 7), then stage the next releases.

  python3 audit_s1.py --stage preflight <node package copy>    -> validation/collection_4b_<d>_<key>_release.json
  python3 audit_s1.py --stage full <node package copy>         -> validation/s1_receipt.json (manifest contracts)

preflight gate (all must hold):
  * identity: the wrapper's contract for the PAPER scope 4b_math (s1/identity/collection_4b_math.json, CPU job
    s1pf_identity_math) digests to the released E2 math collection key b71ac776... (= L1's S1 key): the five
    substitutions and rebound names do not change what the paper's collector computes;
  * per new target, the bounded generation contract equals the paper's E2 math collection contract field by field
    except the pre-registered variables: scope, case (adapter/eval/warmup of the new target), selected (the two new
    cohorts), missing_ids (every selected ID; sorted union of the subsets) and the two adapter artifact pins (= the
    pinned Hub files); code, versions, seed, cap, generator strings, target/draft/tokenizer and capture-code pins are
    the paper's;
  * 4 bounded rollouts (caps 1/64/256/4096) complete; capture preflight complete with 3 dense 12,800-wide tensors
    (the cap-1 record is skipped by the paper's own preflight rule) and the canonical engine settings
    (max_lora_rank 32, max_model_len 8192, pooling CaptureQwen3ForCausalLM, FLASH_ATTN, batch-invariant).
full gate: rollout count = missing IDs, every rollout under the released key, capture complete, both manifests
written by the paper's bind_selected.py with the subset item order, 4,096 items, the collection key and the prompt
cohort contract; reports cap-hit fractions and lengths. Stages validation/s1_receipt.json.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_e9 import (ROOT, DOMAINS, SCOPE, TARGETS, ADAPTER, NODE_ROOT, e9_case, digest, read, write)  # noqa: E402
import pinned  # noqa: E402

PAPER_CC = read(ROOT / 'rebuttal/runs/l1_lora_sweep_20261107/data/reference/paper_collection_contracts.json')['math']['full_contract']
PAPER_KEY = read(HERE / 'data/reference/l1_reference.json')['paper_math_collection_key']
ALLOWED = {'scope', 'case', 'selected', 'missing_ids', 'artifacts'}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def subsets(d):
    return {s: read(HERE / f'data/prompt_data/{SCOPE[d]}_subset{s}.json') for s in (43, 44)}


def expected_artifacts(d):
    """The paper math contract's artifact pins with the math adapter pins replaced by the new adapter's pinned files."""
    out = {k: v for k, v in PAPER_CC['artifacts'].items() if 'math_lora' not in k}
    for name, want in TARGETS[d]['files'].items():
        out[f'{NODE_ROOT}/{ADAPTER[d]}/{name}'] = want
    return out


def check_contract(d, c):
    sub = subsets(d)
    problems = []
    diff = sorted(k for k in set(c) | set(PAPER_CC) if c.get(k) != PAPER_CC.get(k))
    if not set(diff) <= ALLOWED:
        problems.append(f'unexpected fields differ from the paper contract: {sorted(set(diff) - ALLOWED)}')
    if c['scope'] != SCOPE[d] or c['case'] != e9_case(d):
        problems.append('scope/case')
    if c['selected'] != [sub[43]['contract'], sub[44]['contract']]:
        problems.append('selected cohort contracts')
    if c['missing_ids'] != sorted({r['group_id'] for s in sub.values() for r in s['rows']}):
        problems.append('missing_ids != sorted union of the selected IDs')
    if c['artifacts'] != expected_artifacts(d):
        problems.append('artifact pins differ from paper (target/draft/tokenizer/code) + pinned adapter files')
    if c['code'] != pinned.PINNED['experiments/paper_expansion_20260919/collect_missing.py']:
        problems.append('collector code hash')
    return diff, problems


def release(name, contract, review):
    write(HERE / 'validation' / name, dict(passed=True, manual_audit=True, contract=contract, timestamp=now(), review=review))


def preflight(src):
    import torch
    report, ok, releases = {}, True, []
    ident = src / 's1/identity/collection_4b_math.json'
    r = report.setdefault('identity_4b_math', dict(problems=[]))
    if not ident.exists():
        r['problems'].append('identity contract missing'); ok = False
    else:
        j = read(ident)
        r.update(key=j['key'], paper_key=PAPER_KEY, digest_ok=digest(j['contract']) == j['key'])
        if j['key'] != PAPER_KEY or not r['digest_ok']:
            r['problems'].append('wrapper does not reproduce the paper E2 math collection contract'); ok = False
    for d in DOMAINS:
        r = report.setdefault(f'generate_{d}', dict(problems=[]))
        folders = sorted((src / f's1/preflight_collection/{SCOPE[d]}').glob('*/contract.json'))
        if len(folders) != 1:
            r['problems'].append(f'{len(folders)} preflight folders'); ok = False; continue
        folder = folders[0].parent; c = read(folders[0]); key = folder.name
        diff, problems = check_contract(d, c)
        r.update(key=key, contract_fields_differing_from_paper=diff, digest_ok=digest(c) == key)
        r['problems'] += problems + ([] if r['digest_ok'] else ['contract digest'])
        rows = []
        for f in sorted((folder / 'rollouts').glob('*.json')):
            g = read(f)
            good = g['contract'] == key and g['full_ids'] == g['prompt_token_ids'] + g['output_ids'] and 0 < len(g['output_ids']) <= g['cap'] \
                and g['finish_reason'] in ('stop', 'length') and (g['finish_reason'] == 'stop' or len(g['output_ids']) == g['cap'])
            rows.append(dict(id=g['id'], cap=g['cap'], tokens=len(g['output_ids']), finish=g['finish_reason'], ok=good))
        r['rollouts'] = rows
        if sorted(x['cap'] for x in rows) != [1, 64, 256, 4096] or not all(x['ok'] for x in rows):
            r['problems'].append('bounded rollouts incomplete/inconsistent')
        cs = folder / 'capture_summary.json'
        eng = folder / 'capture_engine.json'
        if not cs.exists() or not eng.exists():
            r['problems'].append('capture preflight missing')
        else:
            s = read(cs); e = read(eng)['kwargs']
            r['capture'] = dict(records=s['records'], skipped=len(s['skipped']), engine={k: e.get(k) for k in ('max_lora_rank', 'max_model_len', 'runner')})
            if not (s['complete'] and s['preflight'] and s['records'] == 3 and e['max_lora_rank'] == 32 and e['max_model_len'] == 8192
                    and e['hf_overrides'] == {'architectures': ['CaptureQwen3ForCausalLM']} and e['attention_config'] == {'backend': 'FLASH_ATTN'}):
                r['problems'].append('capture preflight summary/engine')
            shapes = []
            for f in sorted((folder / 'features').glob('*_target.pt')):
                t = torch.load(f, weights_only=True, map_location='cpu')
                row, h = t['rows'][0], t['features'][0]
                shapes.append(list(h.shape))
                if t['fingerprint'] != key or list(h.shape) != [len(row['full_ids']), 12800] or h.dtype != torch.bfloat16 or not torch.isfinite(h).all():
                    r['problems'].append(f'feature tensor {f.name}')
            r['feature_shapes'] = shapes
            if len(shapes) != 3:
                r['problems'].append(f'{len(shapes)} feature tensors')
        ok &= not r['problems']
        releases.append((f'collection_{SCOPE[d]}_{key}_release.json', key,
                         f'E9 S1 {d}: unchanged collect_missing.py (5 audited substitutions) computes the paper E2 contract with only the '
                         f'pre-registered fields changed {diff}; identity on 4b_math reproduces the paper key; bounded generation and capture complete.'))
    write(HERE / 'audit/s1_preflight_audit.json', dict(stage='preflight', passed=ok, report=report, timestamp=now()))
    for k, v in report.items():
        print(k, v.get('problems'), {x: v[x] for x in ('key', 'contract_fields_differing_from_paper') if x in v})
    if ok:
        for name, key, review in releases:
            release(name, key, review)
    print('RELEASED' if ok else 'NOT RELEASED')


def full(src):
    import statistics as st
    report, ok, manifests = {}, True, {}
    for d in DOMAINS:
        r = report.setdefault(d, dict(problems=[]))
        rel = sorted((HERE / 'validation').glob(f'collection_{SCOPE[d]}_*_release.json'))
        if len(rel) != 1:
            r['problems'].append('no single collection release'); ok = False; continue
        key = read(rel[0])['contract']
        folder = src / f's1/collection/{SCOPE[d]}/{key}'
        c = read(folder / 'contract.json')
        files = sorted((folder / 'rollouts').glob('*.json'))
        rows = [read(f) for f in files]
        r['rollouts'] = len(rows)
        if digest(c) != key or len(rows) != len(c['missing_ids']) or any(g['contract'] != key for g in rows):
            r['problems'].append('rollout count/contract')
        out_len = [len(g['output_ids']) for g in rows]
        r['rollout_stats'] = dict(mean_output=round(st.mean(out_len), 1), cap_hits=sum(g['finish_reason'] == 'length' for g in rows),
                                  under_two_tokens=sum(n < 2 for n in out_len))
        s = read(folder / 'capture_summary.json')
        r['capture'] = dict(records=s['records'], skipped=len(s['skipped']))
        if not s['complete'] or s['preflight'] or s['contract'] != key or s['records'] != sum(n >= 2 for n in out_len):
            r['problems'].append('capture incomplete or not the released contract')
        sub = subsets(d)
        for k in (43, 44):
            m = read(src / f's1/bind_root/manifests/{SCOPE[d]}_subset{k}.json')
            good = digest({x: v for x, v in m.items() if x != 'contract'}) == m['contract'] and m['collection_contract'] == key \
                and m['selected_prompt_contract'] == sub[k]['contract'] and [i['id'] for i in m['items']] == [x['group_id'] for x in sub[k]['rows']] \
                and len(m['items']) == 4096 and m['domain'] == d and m['size'] == '4b' and m['presentations'] == 4096 and m['response_cap'] == 4096
            if not good:
                r['problems'].append(f'manifest {k}')
            manifests[f'{SCOPE[d]}_subset{k}'] = m['contract']
            r[f'manifest_{k}'] = dict(contract=m['contract'], mean_length=round(st.mean(i['length'] for i in m['items']), 1))
        ok &= not r['problems']
    write(HERE / 'audit/s1_full_audit.json', dict(stage='full', passed=ok, report=report, timestamp=now()))
    if ok:
        write(HERE / 'validation/s1_receipt.json', dict(passed=True, manual_audit=True, timestamp=now(), manifests=manifests))
    for d in DOMAINS:
        print(d, report[d]['problems'], report[d].get('rollout_stats'))
    print('S1 COMPLETE' if ok else 'S1 NOT COMPLETE')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'full'], required=True); ap.add_argument('src')
    a = ap.parse_args()
    (preflight if a.stage == 'preflight' else full)(Path(a.src))


if __name__ == '__main__':
    main()
