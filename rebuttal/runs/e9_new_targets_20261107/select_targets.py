#!/usr/bin/env python3
"""E9 pre-registered, mechanical selection of two NEW public Qwen3-4B LoRA targets (README section 2.1).

Run locally (needs only the public Hugging Face Hub API; no GPU, no Turing access):
  python3 select_targets.py --snapshot    write data/selection/hub_snapshot.json.gz (full ranked universe, raw fields)
  python3 select_targets.py --screen      apply filters A1-A8 in rank order -> data/selection/candidates.json
  python3 select_targets.py --check       offline: recompute the decision from the saved snapshot/screen records

The rule was written on 2026-11-07, before any E9 output existed and without any speed, acceptance or tau
measurement of any candidate (none exists). The Hub list itself was visible while the rule was written; the
filters encode only (i) compatibility with the paper's UNCHANGED pipeline (collect_missing.py, capture_lora4b.py,
fit_lora.py, evaluate.py, vLLM 0.28 LoRA), (ii) the paper's LoRA-target data protocol (4,096-example subsets
43/44 from a larger pool + 128 disjoint evaluation prompts) and (iii) licence/domain conditions requested by
the plan (E9: new domains, not math, code or KiCad).

Ranking universe U: every model returned by GET /api/models?filter=base_model:adapter:<B> (fully paginated) for
B in BASE_QUERIES, de-duplicated by repo id, sorted by the Hub's `downloads` field (30-day downloads at snapshot
time) descending, ties by repo id. The first two candidates (in that order) that pass A1-A8 are the targets
(A8 also requires the second domain to differ from the first). A9 (output change, checked in the bounded
preflight, never on speed) replaces a target that fails it by the next passing candidate.

Filters (the first failing filter is recorded as the reason):
  A1 PEFT files at the repo root: adapter_config.json and adapter_model.safetensors (no GGUF/merged/sub-folder only)
  A2 model-card licence in LICENCES (permits research use)
  A3 the card declares >= 1 dataset (dataset: tag)
  A4 adapter_config.json at the pinned commit: base_model_name_or_path in ALLOWED_BASES (case-insensitive);
     peft_type LORA; target_modules a non-empty subset of the 7 projections; no modules_to_save; use_dora false;
     bias none; no layers_to_transform/layers_pattern; no rank_pattern/alpha_pattern; r in RANKS
     (capture_lora4b.py serves every non-KiCad scope with max_lora_rank 32, and collect_missing.py passes
     max_lora_rank=max(8, r), which vLLM 0.28 accepts only for 1, 8, 16, 32, 64, ...)
  A5 safetensors header: every tensor is base_model.model.model.layers.<0..35>.<proj>.lora_{A,B}.weight with the
     Qwen3-4B shapes for its r, both factors present, nothing else (no embedding/head/norm tensors)
  A6 some declared dataset exists, is public and not gated, has a licence in LICENCES and a generative
     task_category (GENERATIVE)
  A7 the dataset's own data files (no loading script) give the user-side prompt directly and yield a pool of
     >= 4,097 unique eligible training prompts (prepare_prompt_pools.store_scope needs a pool > 4,096) plus 128
     disjoint held-out evaluation prompts (or a pool >= 4,225 to carve them from); eligibility = rendered prompt
     <= 3,072 tokens, the NanoCoder rule -> prompt_sources.py (mechanical)
  A8 domain is not math, code (programming/query/shell languages) or electronic schematics/KiCad, and differs
     from the domain of an earlier accepted candidate (DOMAIN_REVIEW below records the reading of each card;
     the only judgment step, therefore applied last)
"""
import argparse
import gzip
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PKG = Path(__file__).resolve().parent
SEL = PKG / 'data/selection'
API = 'https://huggingface.co'
BASE_QUERIES = ['Qwen/Qwen3-4B', 'unsloth/Qwen3-4B', 'unsloth/Qwen3-4B-unsloth-bnb-4bit', 'unsloth/qwen3-4b-unsloth-bnb-4bit',
                'unsloth/Qwen3-4B-bnb-4bit']
# The staged target is Qwen/Qwen3-4B@1cfa9a72; the paper's math and NanoCoder adapters declare unsloth 4-bit repackagings
# of the same weights, KiCad declares Qwen/Qwen3-4B. Different weights (-Base, -Instruct-2507, -Thinking-2507, Qwen3.5) excluded.
ALLOWED_BASES = {'qwen/qwen3-4b', 'unsloth/qwen3-4b', 'unsloth/qwen3-4b-unsloth-bnb-4bit', 'unsloth/qwen3-4b-bnb-4bit'}
LICENCES = {'apache-2.0', 'mit', 'bsd-2-clause', 'bsd-3-clause', 'cc0-1.0', 'cc-by-4.0', 'cc-by-sa-4.0', 'cc-by-nc-4.0',
            'cc-by-nc-sa-4.0', 'openrail', 'gpl-3.0', 'lgpl-3.0', 'agpl-3.0', 'unlicense'}
GENERATIVE = {'text-generation', 'text2text-generation', 'question-answering', 'summarization', 'translation', 'conversational'}
PROJ = {'q_proj': (2560, 4096), 'k_proj': (2560, 1024), 'v_proj': (2560, 1024), 'o_proj': (4096, 2560),
        'gate_proj': (2560, 9728), 'up_proj': (2560, 9728), 'down_proj': (9728, 2560)}
RANKS = set(range(1, 9)) | {16, 32}
KEY = re.compile(r'^base_model\.model\.model\.layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'
                 r'\.lora_(A|B)\.weight$')
NEED_PROMPTS = 4096 + 1 + 128

# A7 detail: when the adapter card names the dataset subset it was trained on, only that subset supplies prompts (the
# paper evaluated every LoRA target on its own task's prompts). Added at rank 353 (the first multi-subset dataset reached);
# it cannot change an earlier decision because a subset never has more prompts than the whole dataset.
CARD_SUBSET = {
    'KingLLM/medical-finetuned': {'Malikeh1375/medical-question-answering-datasets': 'chatdoctor_healthcaremagic'},
}
CARD_SUBSET_EVIDENCE = {
    'KingLLM/medical-finetuned': 'card table: "Training dataset | chatdoctor_healthcaremagic (5,000 samples)"',
}

# A8: reading of the adapter and dataset cards for candidates that reached the domain step (filled in rank order while
# screening; recorded before any E9 measurement). domain = short label; excluded = math/code/kicad or None.
# Definitions: math = the output solves a mathematical or numerical-reasoning problem (word problems, competition math,
# physics/numeric QA, financial numerical reasoning); code = the output is a program in a programming, query or shell
# language (Python, Rust, SQL, Cypher, Verilog, bash, ...); kicad = electronic schematics/netlists (KiCad, SKiDL, SPICE).
DOMAIN_REVIEW = {
    'paawandesai/qwen3-4b-nacha-writer': dict(
        domain='payments file generation (NACHA ACH fixed-width bank files from a plain-language payment spec)', excluded=None,
        evidence='card: "given a plain-language payment spec ... output a complete NACHA ACH file"; dataset tags nacha, ach, payments, fixed-width'),
    'hikewa/eisv-lumen-teacher': dict(
        domain='embodied-agent expression tokens from sensor trajectories', excluded=None,
        evidence='card: maps EISV trajectory shapes to primitive expression tokens'),
    'KittyLM/kittylm-qwen3-4b': dict(
        domain='persona chat (kitten-style role-play answers to general questions)', excluded=None,
        evidence='card tags persona, roleplay; "answers everything in kitten language"'),
    'JevAgentHarness/AgentDecision-4B': dict(domain='agent decision classification', excluded=None, evidence='dataset task: multiple-choice/text-classification'),
    'JevAgentHarness/AgentDecision-4B-v1': dict(domain='agent decision classification', excluded=None, evidence='dataset task: multiple-choice/text-classification'),
    'nisaralll/soro-kev-4b': dict(domain='tool-harness classification', excluded=None, evidence='dataset task: text-classification'),
    'Tanatas298/qwen3-4b-finqa-lora': dict(domain='financial numerical reasoning QA', excluded='math',
        evidence='dataset ibm-research/finqa = numerical reasoning over financial reports (answers are arithmetic programs)'),
    'Chloemp/qwen3-4b-text2sql-lora': dict(domain='text-to-SQL', excluded='code', evidence='datasets synthetic_text_to_sql, spider: output is SQL'),
    'Ridopandi/qwen3-4b-text2cypher-en-id-qlora': dict(domain='text-to-Cypher', excluded='code', evidence='dataset movies-text2cypher: output is a Cypher query'),
    'Werea-co/Werea-KVKK-Agent-4B': dict(domain='Turkish privacy-law (KVKK) workflow assistant', excluded=None,
        evidence='card: structured, cited KVKK workflow suggestions; dataset tags legal-ai, privacy, turkish'),
    'aaravshirpurkar/turiya-model': dict(domain='philosophy dialogue (Advaita Vedanta)', excluded=None,
        evidence='card tags philosophy, vedanta; ShareGPT dialogue pairs'),
    'girenit/girenit-KVKK-Agent-4B': dict(domain='Turkish privacy-law (KVKK) workflow assistant', excluded=None,
        evidence='card/dataset: KVKK workflow assistant (same family as Werea-KVKK)'),
    'ribeiroyuri/CampoVivo-Qwen3-4B-Instruct': dict(domain='Portuguese customer-support assistant (fictional agritech company)', excluded=None,
        evidence='card: 645 support conversations in Portuguese'),
    'KingLLM/medical-finetuned': dict(domain='medical consultation QA (patient question -> doctor answer)', excluded=None,
        evidence='card: "acts as an expert medical doctor, providing diagnosis guidance and treatment advice"; trained on chatdoctor_healthcaremagic'),
    'u-opsd/qwen3-4b-thinking': dict(domain='math reasoning', excluded='math', evidence='dataset Openthoughts_math_30k'),
    'Xerxes-28/AEGIS-Mini-1.0-4B-LoRA': dict(domain='math/physics reasoning', excluded='math', evidence='datasets MATH-500, high-school-physics'),
}


def http_json(url, retries=4):
    """Response object (snapshot pagination needs the Link header); None on 404."""
    import requests
    for k in range(retries):
        try:
            r = requests.get(url, timeout=(15, 60))
            if r.status_code in (401, 404):   # the Hub answers 401 for repositories that do not exist (anonymous)
                return None
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            if k == retries - 1:
                raise
            print('retry', url, e, flush=True); time.sleep(5 * (k + 1))


def snapshot():
    rows, raw_counts = {}, {}
    for b in BASE_QUERIES:
        url = f'{API}/api/models?filter=base_model:adapter:{b}&sort=downloads&direction=-1&limit=1000&full=true'
        n = 0
        while url:
            r = http_json(url)
            for m in r.json():
                n += 1
                sib = [s['rfilename'] for s in m.get('siblings', [])]
                row = rows.setdefault(m['id'], dict(id=m['id'], sha=m.get('sha'), downloads=m.get('downloads', 0), likes=m.get('likes', 0),
                                                    gated=m.get('gated'), private=m.get('private'), created=m.get('createdAt'),
                                                    last_modified=m.get('lastModified'), tags=m.get('tags', []),
                                                    root_files=sorted(s for s in sib if '/' not in s), n_files=len(sib), queries=[]))
                row['queries'].append(b)
            nxt = r.links.get('next', {}).get('url')
            url = nxt
        raw_counts[b] = n
    ranked = sorted(rows.values(), key=lambda m: (-(m['downloads'] or 0), m['id']))
    for i, m in enumerate(ranked):
        m['rank'] = i + 1
    out = dict(taken_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), base_queries=BASE_QUERIES, raw_counts=raw_counts,
               unique=len(ranked), sort='downloads (30-day, Hub API field) desc, repo id asc', models=ranked)
    SEL.mkdir(parents=True, exist_ok=True)
    with gzip.open(SEL / 'hub_snapshot.json.gz', 'wt') as f:
        json.dump(out, f, indent=0)
    print('snapshot', out['taken_utc'], raw_counts, 'unique', len(ranked))


def load_snapshot():
    with gzip.open(SEL / 'hub_snapshot.json.gz', 'rt') as f:
        return json.load(f)


def licence(tags):
    return [t.split(':', 1)[1] for t in tags if t.startswith('license:')]


def datasets_of(tags):
    return [t.split(':', 1)[1] for t in tags if t.startswith('dataset:')]


def check_config(cfg):
    base = str(cfg.get('base_model_name_or_path') or '').lower()
    tm = cfg.get('target_modules')
    reasons = []
    if base not in ALLOWED_BASES:
        reasons.append(f'base {cfg.get("base_model_name_or_path")!r} not an allowed Qwen3-4B id')
    if cfg.get('peft_type') != 'LORA':
        reasons.append(f'peft_type {cfg.get("peft_type")}')
    if not isinstance(tm, list) or not tm or not set(tm) <= set(PROJ):
        reasons.append(f'target_modules {tm if isinstance(tm, list) else "regex/str"} not within the 7 projections')
    if cfg.get('modules_to_save'):
        reasons.append(f'modules_to_save {cfg.get("modules_to_save")}')
    if cfg.get('use_dora'):
        reasons.append('use_dora')
    if cfg.get('bias', 'none') != 'none':
        reasons.append(f'bias {cfg.get("bias")}')
    if cfg.get('layers_to_transform') is not None or cfg.get('layers_pattern'):
        reasons.append('layers_to_transform/layers_pattern set')
    if cfg.get('rank_pattern') or cfg.get('alpha_pattern'):
        reasons.append('rank_pattern/alpha_pattern set')
    if cfg.get('r') not in RANKS:
        reasons.append(f'r={cfg.get("r")} not servable by the unchanged capture/collector (needs r in 1..8, 16 or 32)')
    return reasons


def safetensors_header(repo, sha):
    sys.path.insert(0, str(PKG))
    import hubfetch   # large-file CDN is reached through the Turing login node (stdout only), see hubfetch.py
    return hubfetch.safetensors_header(repo, sha)


def check_tensors(header, r):
    reasons, seen = [], {}
    for k, v in header.items():
        if k == '__metadata__':
            continue
        m = KEY.match(k)
        if not m:
            reasons.append(f'unexpected tensor {k}')
            continue
        layer, proj, ab = int(m.group(1)), m.group(3), m.group(4)
        fin, fout = PROJ[proj]
        want = [r, fin] if ab == 'A' else [fout, r]
        if not 0 <= layer < 36 or v['shape'] != want:
            reasons.append(f'{k} shape {v["shape"]} != {want}')
        seen.setdefault((layer, proj), set()).add(ab)
    if not seen:
        reasons.append('no LoRA tensors')
    if any(s != {'A', 'B'} for s in seen.values()):
        reasons.append('incomplete A/B pairs')
    return reasons[:5], len(seen)


def check_dataset(name):
    r = http_json(f'{API}/api/datasets/{name}')
    if r is None:
        return dict(name=name, ok=False, reason='dataset not found on the Hub (404/401 anonymous)')
    d = r.json()
    lic = licence(d.get('tags', []))
    cats = [t.split(':', 1)[1] for t in d.get('tags', []) if t.startswith('task_categories:')]
    files = [s['rfilename'] for s in d.get('siblings', [])]
    info = dict(name=name, sha=d.get('sha'), gated=d.get('gated'), private=d.get('private'), licence=lic, task_categories=cats,
                files=files[:40], downloads=d.get('downloads'))
    if d.get('private') or d.get('gated'):
        return dict(info, ok=False, reason=f'dataset gated/private ({d.get("gated")})')
    if not set(lic) & LICENCES:
        return dict(info, ok=False, reason=f'dataset licence {lic or "missing"} not in allowlist')
    if not set(cats) & GENERATIVE:
        return dict(info, ok=False, reason=f'dataset task_categories {cats or "missing"} not generative')
    return dict(info, ok=True, reason=None)


CACHE = PKG / 'sources/screen_cache.json'


def cached(key, fn):
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    if key not in cache:
        cache[key] = fn()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache, indent=0))
    return cache[key]


def screen(stop_after=2):
    snap = load_snapshot()
    sys.path.insert(0, str(PKG))
    import prompt_sources
    accepted, table = [], []
    for m in snap['models']:
        row = dict(rank=m['rank'], id=m['id'], sha=m['sha'], downloads=m['downloads'], licence=licence(m['tags']),
                   datasets=datasets_of(m['tags']))
        table.append(row)
        if not {'adapter_config.json', 'adapter_model.safetensors'} <= set(m['root_files']):
            row.update(stage='A1', reason='no PEFT adapter_config.json + adapter_model.safetensors at repo root'); continue
        if m.get('gated') or m.get('private'):
            row.update(stage='A1', reason=f'model gated/private ({m.get("gated")})'); continue
        if not set(row['licence']) & LICENCES:
            row.update(stage='A2', reason=f'licence {row["licence"] or "missing"} not in allowlist'); continue
        if not row['datasets']:
            row.update(stage='A3', reason='card declares no dataset'); continue
        cfg = cached(f'cfg:{m["id"]}@{m["sha"]}', lambda: http_json(f'{API}/{m["id"]}/resolve/{m["sha"]}/adapter_config.json').json())
        row['config'] = {k: cfg.get(k) for k in ('base_model_name_or_path', 'peft_type', 'r', 'lora_alpha', 'target_modules', 'modules_to_save',
                                                 'use_dora', 'use_rslora', 'bias', 'layers_to_transform', 'task_type')}
        bad = check_config(cfg)
        if bad:
            row.update(stage='A4', reason='; '.join(bad)); continue
        bad, modules = check_tensors(cached(f'hdr:{m["id"]}@{m["sha"]}', lambda: safetensors_header(m['id'], m['sha'])), cfg['r'])
        row['lora_modules'] = modules
        if bad:
            row.update(stage='A5', reason='; '.join(bad)); continue
        ds = [cached(f'ds:{d}', lambda d=d: check_dataset(d)) for d in row['datasets']]
        row['dataset_checks'] = ds
        good = [d for d in ds if d['ok']]
        if not good:
            row.update(stage='A6', reason=' | '.join(f'{d["name"]}: {d["reason"]}' for d in ds)); continue
        res = cached(f'a8:{m["id"]}@{m["sha"]}', lambda: prompt_sources.count(m['id'], [d['name'] for d in good], CARD_SUBSET.get(m['id'])))
        row['prompts'] = res
        if not res['ok']:
            row.update(stage='A7', reason=res['reason']); continue
        review = DOMAIN_REVIEW.get(m['id'])
        if review is None:
            row.update(stage='A8', reason='MANUAL DOMAIN REVIEW REQUIRED (add to DOMAIN_REVIEW, then rerun)')
            print('needs domain review:', m['id'], [d['name'] for d in good]); break
        row['domain'] = review['domain']
        if review['excluded']:
            row.update(stage='A8', reason=f'domain {review["excluded"]} excluded ({review["evidence"]})'); continue
        if any(a['domain'] == review['domain'] for a in accepted):
            row.update(stage='A8', reason='same domain as an earlier accepted target'); continue
        row.update(stage='accepted', reason=None)
        accepted.append(row)
        print('ACCEPTED', m['rank'], m['id'], m['downloads'], review['domain'], flush=True)
        if len(accepted) == stop_after:
            break
    out = dict(rule='README section 2.1 / select_targets.py docstring', screened_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
               snapshot_utc=snap['taken_utc'], universe=snap['unique'], screened=len(table),
               accepted=[dict(rank=a['rank'], id=a['id'], sha=a['sha'], downloads=a['downloads'], domain=a['domain'],
                              licence=a['licence'], datasets=[d['name'] for d in a['dataset_checks'] if d['ok']],
                              dataset_sha={d['name']: d['sha'] for d in a['dataset_checks'] if d['ok']}, config=a['config'],
                              prompts=a['prompts']) for a in accepted],
               candidates=table)
    (SEL / 'candidates.json').write_text(json.dumps(out, indent=1) + '\n')
    print('screened', len(table), 'accepted', [a['id'] for a in accepted])


def check():
    """Offline consistency check of the saved screen against the saved snapshot (used by test_cpu.py)."""
    snap = load_snapshot()
    cand = json.loads((SEL / 'candidates.json').read_text())
    ranked = [m['id'] for m in snap['models']]
    ids = [c['id'] for c in cand['candidates']]
    assert ids == ranked[:len(ids)], 'screen must walk the snapshot in rank order without skipping'
    acc = [c for c in cand['candidates'] if c['stage'] == 'accepted']
    assert [a['id'] for a in acc] == [a['id'] for a in cand['accepted']] and len(acc) == 2
    assert acc[0]['domain'] != acc[1]['domain']
    for c in cand['candidates']:
        assert c['stage'] in ('A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8', 'accepted'), c
        assert (c['stage'] == 'accepted') == (c['reason'] is None)
        if c['stage'] == 'A2':
            assert not set(c['licence']) & LICENCES
        if c['stage'] not in ('A1', 'A2', 'A3'):
            assert c['datasets']
        if 'config' in c and c['stage'] not in ('A4',):
            assert not check_config(c['config'] | {'peft_type': c['config']['peft_type']}), c['id']
    # the downloads ranking is monotone and both accepted targets precede every later candidate
    dl = [c['downloads'] for c in cand['candidates']]
    assert all(a >= b for a, b in zip(dl, dl[1:]))
    return cand


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--snapshot', action='store_true'); g.add_argument('--screen', action='store_true'); g.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.snapshot:
        snapshot()
    elif a.screen:
        screen()
    else:
        c = check(); print('SELECTION_CHECK_OK', [x['id'] for x in c['accepted']])
