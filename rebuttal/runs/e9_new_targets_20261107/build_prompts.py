#!/usr/bin/env python3
"""Build the E9 prompt data (CPU, local, offline once sources/ is populated). Writes only inside this package.

  python3 build_prompts.py            -> data/prompt_data, data/cache_inventory, data/reuse, data/eval, data/prompts_provenance.json

Per target (common_e9.TARGETS), following README section 2.3:
 1. Data files = the files A7 counted (data/selection/candidates.json), SHA-256-checked; prompts by prompt_sources.extract
    (generic message rule, the paper's question_key de-duplication, <= 3,072 rendered prompt tokens).
 2. 128 evaluation prompts = Random(20261107).sample(sorted(candidates, key=question_key), 128) from the held-out files
    (NACHA: the publisher's seven evaluation files) or, when the dataset has no held-out file (medical), from the pool,
    and those 128 are then removed from the pool.
 3. Fit subsets 43/44 (4,096 each) = the paper's UNCHANGED experiments/paper_expansion_20260919/prepare_prompt_pools.py
    store_scope(name, pool, original=[], heldout=<the 128 evaluation rows>, n=4096, provenance) with only its output
    folder OUT rebound (to sources/prompt_build); the subset files are copied byte-for-byte to data/prompt_data/.
 4. Cache inventories (every selected ID missing: a new domain has no cached record), an empty reuse approval for the
    paper's bind_selected.py, the evaluation file and the warmup file (first 8 rows of subset 43; evaluate.py uses 2).
 5. Decontamination: evaluation vs fit prompts disjoint by question_key, by rendered token sequence and by an
    alphanumeric-only normalized text key; medical: the adapter's own chat template renders every prompt to the same
    token IDs as the base Qwen3-4B template (so the pre-registered base tokenizer is immaterial for the prompts).
"""
import importlib.util
import json
import random
import re
import shutil
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_e9 import (ROOT, X, TARGETS, SCOPE, EVAL_SEED, EVAL_N, SUBSETS, FIT_EXAMPLES, digest, read, sha, write)  # noqa: E402
import prompt_sources  # noqa: E402

OUT_BUILD = PKG / 'sources/prompt_build'
DATA = PKG / 'data'
STAGE_HASHES = ROOT / 'rebuttal/runs/node_stage_20261106/expected_model_hashes.json'   # staged Qwen/Qwen3-4B@1cfa9a72


def paper_prepare_prompt_pools():
    """Import the paper's prepare_prompt_pools.py unchanged (its own `from common import ...` -> paper common)."""
    sys.path.insert(0, str(X))
    for k in ('common',):
        sys.modules.pop(k, None)
    spec = importlib.util.spec_from_file_location('prepare_prompt_pools', X / 'prepare_prompt_pools.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def norm_alnum(text):
    return re.sub(r'[^0-9a-z]+', '', text.lower())


def files_of(d):
    cand = read(DATA / 'selection/candidates.json')
    acc = next(a for a in cand['accepted'] if a['id'] == TARGETS[d]['repo'])
    t = TARGETS[d]
    assert acc['sha'] == t['revision'] and acc['prompts']['rev'] == t['dataset_revision'] and acc['prompts'].get('subset') == t['subset']
    assert acc['prompts']['eval_from'] == t['eval_from']
    folder = prompt_sources.SRC / t['dataset'].replace('/', '__') / t['dataset_revision']
    out = []
    for f in acc['prompts']['files']:
        local = folder / f['path']
        assert sha(local) == f['sha256'], f'source file changed: {local}'
        out.append(dict(f, local=str(local)))
    return out


def build(d, pp, tok):
    t = TARGETS[d]
    files = files_of(d)
    pool, held, stats = prompt_sources.extract(files, tok)
    cands = sorted((held if t['eval_from'] == 'heldout' else pool).values(), key=lambda r: r['key'])
    chosen = random.Random(EVAL_SEED).sample(cands, EVAL_N)
    eval_keys = {r['key'] for r in chosen}
    if t['eval_from'] == 'pool':
        pool = {k: v for k, v in pool.items() if k not in eval_keys}
    eval_rows = [dict(group_id=f'{d}/{r["key"]}', messages=r['messages'], reference=r['reference'], source=r['source'],
                      prompt_tokens=r['prompt_tokens']) for r in chosen]
    pool_rows = [dict(group_id=f'{d}/{r["key"]}', messages=r['messages'], source=r['source'], prompt_tokens=r['prompt_tokens'])
                 for r in sorted(pool.values(), key=lambda r: r['key'])]
    provenance = dict(dataset=t['dataset'], revision=t['dataset_revision'], subset=t['subset'], licence=t['dataset_licence'],
                      files={f['path']: f['sha256'] for f in files},
                      filter='E9 generic prompt rule (prompt_sources.py); question_key de-duplication; rendered prompt <= 3072 tokens '
                             '(base Qwen3-4B template, enable_thinking=False); 128 evaluation prompts excluded',
                      eval_selection=f'Random({EVAL_SEED}).sample(sorted({t["eval_from"]}, key=question_key), {EVAL_N})')
    pp.OUT = OUT_BUILD
    summary = pp.store_scope(SCOPE[d], pool_rows, [], eval_rows, FIT_EXAMPLES, provenance)
    assert summary['status'] == 'prompt_cohorts_prepared_not_gpu_released', summary
    report = dict(domain=d, extraction=stats, pool_unique=len(pool_rows), heldout_unique=len(held), eval_from=t['eval_from'],
                  store_scope=summary, files={})
    subsets = {}
    for s in SUBSETS:
        src = OUT_BUILD / f'{SCOPE[d]}_subset{s}.json'
        dst = DATA / f'prompt_data/{SCOPE[d]}_subset{s}.json'
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        subsets[s] = read(dst)
        inv = dict(scope=SCOPE[d], seed=s, selection_contract=subsets[s]['contract'], selected_count=FIT_EXAMPLES, candidate_count=0,
                   missing_count=FIT_EXAMPLES, missing_ids=sorted(r['group_id'] for r in subsets[s]['rows']), candidates={},
                   scanned_files=0, errors=[], training_ready=False,
                   qualification='E9 new domain: no cached record exists for this target; every selected record is collected')
        write(DATA / f'cache_inventory/{SCOPE[d]}_subset{s}.json', inv)
    reuse = dict(scope=SCOPE[d], checked_records=0, candidate_union=0, errors=[], approved_records={},
                 inventory_sha256={str(s): sha(DATA / f'cache_inventory/{SCOPE[d]}_subset{s}.json') for s in SUBSETS},
                 preflight=False, manual_audit=True, full_gpu_release=False, passed=True,
                 qualification='E9 new domain: the approved reuse set is empty by construction (no historical cache exists).',
                 review='Empty approval; required only because bind_selected.py takes a reuse audit argument.')
    write(DATA / f'reuse/{SCOPE[d]}_empty_reuse.json', reuse)
    write(DATA / f'eval/{SCOPE[d]}_eval.json', eval_rows)
    write(DATA / f'eval/{SCOPE[d]}_warmup.json', subsets[43]['rows'][:8])
    # ---- decontamination and rendering checks
    fit = {r['group_id']: r for s in SUBSETS for r in subsets[s]['rows']}
    keys_fit = {prompt_sources.question_key(r) for r in fit.values()}
    keys_eval = {prompt_sources.question_key(r) for r in eval_rows}

    def ids(m, template=None):
        return tuple(tok.apply_chat_template(m, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False,
                                             **({'chat_template': template} if template else {})))
    tok_fit = {ids(r['messages']) for r in fit.values()}
    tok_eval = [ids(r['messages']) for r in eval_rows]
    alnum_fit = {norm_alnum(prompt_sources.user_text(r)) for r in fit.values()}
    checks = dict(eval_rows=len(eval_rows), unique_eval_keys=len(keys_eval), fit_union=len(fit),
                  question_key_overlap=len(keys_fit & keys_eval), token_overlap=sum(t_ in tok_fit for t_ in tok_eval),
                  alnum_text_overlap=sum(norm_alnum(prompt_sources.user_text(r)) in alnum_fit for r in eval_rows),
                  subset_overlap_43_44=len({r['group_id'] for r in subsets[43]['rows']} & {r['group_id'] for r in subsets[44]['rows']}),
                  eval_prompt_tokens=dict(min=min(map(len, tok_eval)), max=max(map(len, tok_eval)),
                                          mean=round(sum(map(len, tok_eval)) / len(tok_eval), 1)))
    tmpl = PKG / f'sources/adapters/{d}/chat_template.jinja'
    if tmpl.exists():   # the adapter ships its own template (medical: Unsloth's Qwen3 template, = NanoCoder's)
        text = tmpl.read_text()
        rows = list(fit.values()) + eval_rows
        same = sum(ids(r['messages']) == ids(r['messages'], text) for r in rows)
        checks['adapter_template'] = dict(sha256=sha(tmpl), prompts=len(rows), identical_token_ids=same)
        assert same == len(rows), f'{d}: adapter chat template renders {len(rows) - same} prompts differently'
    assert checks['question_key_overlap'] == checks['token_overlap'] == checks['alnum_text_overlap'] == 0, checks
    assert checks['unique_eval_keys'] == EVAL_N
    report['checks'] = checks
    for p in [DATA / f'prompt_data/{SCOPE[d]}_subset{s}.json' for s in SUBSETS] + \
             [DATA / f'cache_inventory/{SCOPE[d]}_subset{s}.json' for s in SUBSETS] + \
             [DATA / f'reuse/{SCOPE[d]}_empty_reuse.json', DATA / f'eval/{SCOPE[d]}_eval.json', DATA / f'eval/{SCOPE[d]}_warmup.json']:
        report['files'][str(p.relative_to(PKG))] = sha(p)
    report['subset_contracts'] = {s: subsets[s]['contract'] for s in SUBSETS}
    report['pool_file'] = dict(path=str((OUT_BUILD / f'{SCOPE[d]}_pool.json').relative_to(PKG)), sha256=sha(OUT_BUILD / f'{SCOPE[d]}_pool.json'))
    print(d, json.dumps(checks), flush=True)
    return report


def main():
    expected = read(STAGE_HASHES)
    for n in ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'):
        assert sha(prompt_sources.TOKENIZER / n) == expected[f'dflash_qwen3_4b/target/{n}'], f'local tokenizer {n} != staged target'
    tok = prompt_sources.tokenizer()
    pp = paper_prepare_prompt_pools()
    # the package's key functions are the paper's (identity on random strings is also checked in test_cpu.py)
    for s in ['a  b\nc', ' x ', 'Natalia sold clips']:
        assert pp.text_key(s) == prompt_sources.text_key(s)
    row = dict(messages=[dict(role='system', content='s'), dict(role='user', content='u1'), dict(role='user', content='u2')])
    assert pp.question_key(row) == prompt_sources.question_key(row) and pp.user_text(row) == prompt_sources.user_text(row)
    out = dict(code={'build_prompts.py': sha(__file__), 'prompt_sources.py': sha(PKG / 'prompt_sources.py'),
                     'prepare_prompt_pools.py': sha(X / 'prepare_prompt_pools.py')},
               tokenizer={n: sha(prompt_sources.TOKENIZER / n) for n in ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt')},
               targets={})
    for d in TARGETS:
        out['targets'][d] = build(d, pp, tok)
    write(DATA / 'prompts_provenance.json', out)
    print('PROMPTS_OK', {d: out['targets'][d]['subset_contracts'] for d in TARGETS})


if __name__ == '__main__':
    main()
