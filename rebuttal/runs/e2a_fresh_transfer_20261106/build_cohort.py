#!/usr/bin/env python3
"""E2a: build fresh, never-used 128-prompt cohorts for MATH, GSM8K, Code (LiveCodeBench), Chat
(UltraFeedback ultrachat) and CodeAlpaca, rendered for both Qwen3 and Llama-3.1. CPU only.

Pre-registered rule (rebuttal/plan.md, Section 9; README.md here). Decided before any output exists:
  * Construction = historical builder (experiments/dflash_phase2_20260913/t4/upstream/experiments/
    auf_vllm/build_workload_manifests.py): seed 20260911, per-workload random.Random(seed).shuffle of
    the source rows in file order, template-group-key dedup, cross-workload group exclusion, fixed
    suffixes (MATH/GSM boxed answer; code "Write a correct Python 3 solution..."; none for chat and
    CodeAlpaca), single user turn, Qwen3 template with thinking disabled, Llama-3.1 template with the
    historical date string, prompt <= 3,056 tokens under both tokenizers.
  * For MATH/GSM/Code the historical 260 rows (development, confirmation, warmup) must be reproduced
    as an ordered subsequence of the seeded shuffle; selection resumes strictly after the last one.
    Chat (ultrachat.jsonl) and CodeAlpaca (publisher test split) start at the beginning of the
    seeded order.
  * A candidate is rejected if its source ID, template group, normalized prompt or rendered token list
    appears anywhere in exposure/exposure_index.json (scan_exposure.py: the whole repository,
    including the September fresh cohorts), or in another workload's selection.
  * The first 128 surviving candidates are taken. No candidate is looked at beyond this rule.
Outputs: data/{qwen,llama}/<workload>_fresh.json (historical record schema) and data/cohort_provenance.json.
"""
import collections, hashlib, json, random, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from scan_exposure import groupkey, exact, toks  # noqa: E402

SEED = 20260911
MAX_PROMPT = 3056
COUNT = 128
HIST = {'qwen': ROOT / 'experiments/dflash_phase2_20260913/data/workloads/qwen',
        'llama': ROOT / 'experiments/dflash_phase2_20260913/data/workloads/llama'}
MATCHED = ROOT / 'experiments/dflash_matched_domain_20260922/data/frozen'
SRC = Path(json.loads((HERE / 'sources/receipt.json').read_text())['src_dir'])
QWEN_TOK = ROOT / 'model_staging/dflash_qwen3_8b/target'
LLAMA_TOK = HERE / 'sources/llama_tokenizer'
SUFFIX = {'math': '\nSolve the problem and put your final answer within \\boxed{}.',
          'gsm': '\nSolve the problem and put your final answer within \\boxed{}.',
          'code': '\nWrite a correct Python 3 solution. Return the solution in a Python code block.'}
WORKLOADS = ['math', 'gsm', 'code', 'chat', 'codealpaca']
HISTORICAL = {'math', 'gsm', 'code'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''): h.update(c)
    return h.hexdigest()


def load(w):
    import pyarrow.parquet as pq
    if w == 'math':
        rows = pq.read_table(ROOT / 'experiments/fresh_cohort_20260925/sources/math_test.parquet').to_pylist()
        return [{'row_id': f'math:{i}', 'problem': r['problem']} for i, r in enumerate(rows)]
    if w == 'gsm':
        rows = pq.read_table(SRC / 'gsm8k_test.parquet').to_pylist()
        return [{'row_id': f'gsm:{i}', 'problem': r['question']} for i, r in enumerate(rows)]
    if w == 'code':
        out = []
        for line in (HERE / 'sources/lcb_light.jsonl').read_text().splitlines():
            r = json.loads(line)
            problem = r['question_content'] + (('\n\nStarter code:\n' + r['starter_code']) if r.get('starter_code') else '')
            out.append({'row_id': f"lcb:{r['platform']}:{r['question_id']}", 'problem': problem,
                        'question_content': r['question_content']})
        return out
    if w == 'chat':
        rows = [json.loads(l) for l in (SRC / 'ultrachat.jsonl').read_text().splitlines()]
        assert len(rows) == 9929
        return [{'row_id': f'ultrachat-derived:{i}', 'problem': r['instruction']} for i, r in enumerate(rows)]
    rows = pq.read_table(SRC / 'codealpaca_test.parquet').to_pylist()
    return [{'row_id': f'codealpaca/test/{i}', 'problem': r['prompt']} for i, r in enumerate(rows)]


def content(row, w):
    return row['problem'] + SUFFIX.get(w, '')


def main():
    from transformers import AutoTokenizer
    qtok = AutoTokenizer.from_pretrained(str(QWEN_TOK), local_files_only=True)
    ltok = AutoTokenizer.from_pretrained(str(LLAMA_TOK), local_files_only=True)

    # Llama-3.1 inserts "Today Date: ..." into the system header; pin the historical string.
    probe = json.loads((HIST['llama'] / 'math_confirmation.json').read_text())[0]
    m = re.search(r'Today Date: (\d{1,2} \w{3} \d{4})', ltok.decode(probe['prompt_token_ids']))
    assert m, 'historical llama date not found'
    DATE = m.group(1)

    def render(text, fam):
        if fam == 'qwen':
            s = qtok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
            return qtok.encode(s, add_special_tokens=False)
        s = ltok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False,
                                     add_generation_prompt=True, date_string=DATE)
        return ltok.encode(s, add_special_tokens=False)

    # Rendering self-check: every historical confirmation row re-renders byte-identically (both families),
    # and the matched-domain CodeAlpaca confirmation rows re-render identically under Qwen.
    for fam in ('qwen', 'llama'):
        for w in ('math', 'gsm', 'code', 'chat'):
            for r in json.loads((HIST[fam] / f'{w}_confirmation.json').read_text()):
                assert render(r['messages'][0]['content'], fam) == r['prompt_token_ids'], (fam, w, r['source_row_id'])
    for r in json.loads((MATCHED / 'codealpaca_confirmation.json').read_text())['rows']:
        assert render(r['messages'][0]['content'], 'qwen') == r['prompt_token_ids_by_family']['qwen'], r['source_row_id']

    exposure = json.loads((HERE / 'exposure/exposure_index.json').read_text())
    ex_ids, ex_groups = set(exposure['ids']), set(exposure['groups'])
    ex_exact, ex_tokens = set(exposure['exact']), set(exposure['tokens'])
    chosen = set()
    for fam in HIST.values():
        for f in fam.glob('*.json'):
            chosen.update(r['id'] for r in json.loads(f.read_text()))
    for f in MATCHED.glob('codealpaca_*.json'):
        d = json.loads(f.read_text())
        if isinstance(d, dict) and 'rows' in d:
            chosen.update(groupkey(r['messages'][0]['content']) for r in d['rows'])

    report = {}
    for w in WORKLOADS:
        items = load(w)
        random.Random(SEED).shuffle(items)
        last = -1
        if w in HISTORICAL:
            hist = [r['source_row_id'] for s in ('development', 'confirmation', 'warmup')
                    for r in json.loads((HIST['qwen'] / f'{w}_{s}.json').read_text())]
            position = {row['row_id']: i for i, row in enumerate(items)}
            pos = [position[r] for r in hist]
            assert pos == sorted(pos), f'{w}: historical order is not a subsequence of the seeded shuffle'
            last = pos[-1]
        seen = {groupkey(row['problem']) for row in items[:last + 1]}
        selected, skipped = [], collections.Counter()
        for row in items[last + 1:]:
            key = groupkey(row['problem'])
            if not key or key in seen: skipped['duplicate_or_empty'] += 1; continue
            seen.add(key)
            keys = {key, groupkey(row.get('question_content', row['problem']))}
            if keys & chosen or keys & ex_groups: skipped['exposed_group_or_other_workload'] += 1; continue
            if row['row_id'] in ex_ids: skipped['exposed_source_id'] += 1; continue
            text = content(row, w)
            if exact(row['problem']) in ex_exact or exact(text) in ex_exact: skipped['exposed_exact_prompt'] += 1; continue
            q, l = render(text, 'qwen'), render(text, 'llama')
            if max(len(q), len(l)) > MAX_PROMPT: skipped['prompt_above_3056'] += 1; continue
            if toks(q) in ex_tokens or toks(l) in ex_tokens: skipped['exposed_prompt_tokens'] += 1; continue
            selected.append(dict(id=key, text=text, q=q, l=l, source_row_id=row['row_id']))
            chosen |= keys
            if len(selected) == COUNT: break
        assert len(selected) == COUNT, (w, len(selected), dict(skipped))
        files = {}
        for fam, field in (('qwen', 'q'), ('llama', 'l')):
            out = [{'id': r['id'], 'messages': [{'role': 'user', 'content': r['text']}],
                    'prompt_token_ids': r[field], 'source_row_id': r['source_row_id']} for r in selected]
            dest = HERE / 'data' / fam / f'{w}_fresh.json'
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
            files[fam] = dict(path=str(dest.relative_to(HERE)), sha256=sha(dest),
                              prompt_tokens_mean=sum(len(r[field]) for r in selected) / COUNT,
                              prompt_tokens_max=max(len(r[field]) for r in selected))
        report[w] = dict(candidates=len(items), historical_last_position=last, selected=COUNT,
                         inspected_after_start=sum(skipped.values()) + COUNT, skipped=dict(skipped), files=files)
        print(w, COUNT, dict(skipped), flush=True)
    (HERE / 'data/cohort_provenance.json').write_text(json.dumps(dict(
        seed=SEED, count=COUNT, max_prompt_tokens_both_families=MAX_PROMPT, llama_date_string=DATE,
        qwen_tokenizer=str(QWEN_TOK.relative_to(ROOT)), qwen_tokenizer_sha256=sha(QWEN_TOK / 'tokenizer.json'),
        llama_tokenizer=json.loads((HERE / 'sources/receipt.json').read_text())['llama_tokenizer'],
        exposure_index_sha256=sha(HERE / 'exposure/exposure_index.json'),
        sources_receipt_sha256=sha(HERE / 'sources/receipt.json'), workloads=report), indent=1) + '\n')


if __name__ == '__main__':
    main()
