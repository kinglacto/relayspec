#!/usr/bin/env python3
"""Build fresh, never-used 128-prompt MATH and Chat (UltraFeedback) T1 cohorts. CPU only.

Construction is the one that produced experiments/dflash_phase2_20260913/data/workloads/qwen/
{math,chat}_confirmation.json, i.e. t4/upstream/experiments/auf_vllm/build_workload_manifests.py
(seed 20260911, per-workload random.Random(seed).shuffle of the source rows in file order,
template group key dedup, cross-workload group exclusion, prompt suffixes, Qwen3 nonthinking
chat template, both-family prompt length <= 3056 tokens).  Records have the same schema as the
historical files: {id (= template group id), messages, prompt_token_ids, source_row_id}.

The historical selection is first reproduced: the 260 historical rows per workload must appear,
in their recorded order (development, confirmation, warmup), as a subsequence of the seeded
shuffle.  Fresh selection resumes strictly AFTER the last historical row (items before it were
already inspected by the historical builder against its own exposure inventory) and additionally
rejects anything in exposure/exposure_index.json (every source ID, template group, normalized
prompt and prompt-token list found anywhere in the local repository) -- scan_exposure.py.
"""
import argparse, collections, hashlib, json, os, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from scan_exposure import groupkey, exact, toks  # noqa: E402

SEED = 20260911
MAX_PROMPT = 3056
COUNT = 128
HIST = ROOT / 'experiments/dflash_phase2_20260913/data/workloads/qwen'
LLAMA_HIST = ROOT / 'experiments/dflash_phase2_20260913/data/workloads/llama'
SOURCES = {
    'math': dict(path=HERE / 'sources/math_test.parquet', field='problem',
                 sha='7dca8d6e41af88ecf82f2b5f36eb5530e083aaaa86ee325f62bd5c31535178c6',
                 dataset='DigitalLearningGmbH/MATH-lighteval', revision='0530c78699ea5e8eb5530600900e1f328b48acad',
                 file='data/test-00000-of-00001.parquet', records=5000),
    'chat': dict(path=Path('/tmp/relayspec_matched_sources/ultrafeedback/sharegpt.jsonl'), field='instruction',
                 sha='f0b7ef2bf54d100acb056646c2993c5f66429ee6d621e2e19105041aa271ef4c',
                 dataset='openbmb/UltraFeedback', revision='40b436560ca83a8dba36114c22ab3c66e43f6d5e',
                 file='sharegpt.jsonl', records=19949, prefix='sharegpt-derived'),
    # Alternative Chat source (same dataset/revision/field, different UltraFeedback sub-file); see README.
    'chat_ultrachat': dict(path=Path(os.environ.get('ULTRACHAT_JSONL', '/tmp/relayspec_fresh_sources/ultrachat.jsonl')),
                           field='instruction', sha='1955e9268ae30eeb414068c2fe482def21a76cbfa6b0a63f4319a8ab19f900ff',
                           dataset='openbmb/UltraFeedback', revision='40b436560ca83a8dba36114c22ab3c66e43f6d5e',
                           file='ultrachat.jsonl', records=9929, prefix='ultrachat-derived'),
}
OUTPUT = {'math': 'math_fresh.json', 'chat': 'chat_fresh_sharegpt.json', 'chat_ultrachat': 'chat_fresh_ultrachat.json'}
HIST_NAME = {'math': 'math', 'chat': 'chat', 'chat_ultrachat': None}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''): h.update(chunk)
    return h.hexdigest()


def load(workload):
    s = SOURCES[workload]
    assert sha(s['path']) == s['sha'], f'{workload} source hash mismatch'
    if workload == 'math':
        import pyarrow.parquet as pq
        data = pq.read_table(s['path']).to_pylist()
        return [{'row_id': f'math:{i}', 'problem': r['problem']} for i, r in enumerate(data)]
    data = [json.loads(line) for line in Path(s['path']).read_text().splitlines()]
    assert len(data) == s['records']
    return [{'row_id': f"{s['prefix']}:{i}", 'problem': r['instruction']} for i, r in enumerate(data)]


def content(row, workload):  # verbatim rule of build_workload_manifests.content
    text = row['problem']
    if workload in {'math', 'gsm'}:
        text += '\nSolve the problem and put your final answer within \\boxed{}.'
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--qwen-tokenizer', default=str(ROOT / 'model_staging/dflash_qwen3_8b/target'))
    ap.add_argument('--llama-tokenizer', default='/tmp/relayspec_matched_sources/llama_tokenizer')
    ap.add_argument('--count', type=int, default=COUNT)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    qtok = AutoTokenizer.from_pretrained(a.qwen_tokenizer, local_files_only=True)
    ltok = AutoTokenizer.from_pretrained(a.llama_tokenizer, local_files_only=True)
    exposure = json.loads((HERE / 'exposure/exposure_index.json').read_text())
    ex_ids, ex_groups = set(exposure['ids']), set(exposure['groups'])
    ex_exact, ex_tokens = set(exposure['exact']), set(exposure['tokens'])

    def render(tok, text, qwen):
        extra = {'enable_thinking': False} if qwen else {}
        s = tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False, add_generation_prompt=True, **extra)
        return tok.encode(s, add_special_tokens=False)

    # Historical groups of all four workloads count as chosen (cross-workload exclusion).
    hist_groups = set()
    for fam in (HIST, LLAMA_HIST):
        for f in fam.glob('*.json'):
            hist_groups.update(r['id'] for r in json.loads(f.read_text()))
    report, fresh_all = {}, {}
    for workload in ['math', 'chat', 'chat_ultrachat']:
        items = load(workload)
        random.Random(SEED).shuffle(items)
        task = 'math' if workload == 'math' else 'chat'
        if HIST_NAME[workload]:
            hist = {split: json.loads((HIST / f'{task}_{split}.json').read_text())
                    for split in ['development', 'confirmation', 'warmup']}
            hist_order = [r['source_row_id'] for s in ['development', 'confirmation', 'warmup'] for r in hist[s]]
            position = {row['row_id']: i for i, row in enumerate(items)}
            pos = [position[r] for r in hist_order]
            assert pos == sorted(pos), f'{workload}: historical order is not a subsequence of the seeded shuffle'
            # Self-check of the template/tokenizer contract on the historical confirmation rows.
            for r in hist['confirmation']:
                assert render(qtok, r['messages'][0]['content'], True) == r['prompt_token_ids'], r['source_row_id']
                src = items[position[r['source_row_id']]]
                assert groupkey(src['problem']) == r['id'] and content(src, task) == r['messages'][0]['content']
            last = pos[-1]
        else:  # no historical draw from this file: start at the beginning of the seeded order
            hist = {'confirmation': json.loads((HIST / 'chat_confirmation.json').read_text())}
            last = -1
        seen = {groupkey(row['problem']) for row in items[:last + 1]}
        chosen = set(hist_groups) | set().union(*[set(v) for v in fresh_all.values()] or [set()])
        selected, skipped = [], collections.Counter()
        for row in items[last + 1:]:
            key = groupkey(row['problem'])
            if not key or key in seen: skipped['duplicate_or_empty'] += 1; continue
            seen.add(key)
            if key in chosen or key in ex_groups: skipped['exposed_group'] += 1; continue
            if row['row_id'] in ex_ids: skipped['exposed_source_id'] += 1; continue
            text = content(row, task)
            if exact(row['problem']) in ex_exact or exact(text) in ex_exact: skipped['exposed_exact_prompt'] += 1; continue
            q, l = render(qtok, text, True), render(ltok, text, False)
            if max(len(q), len(l)) > MAX_PROMPT: skipped['prompt_above_3056'] += 1; continue
            if toks(q) in ex_tokens: skipped['exposed_prompt_tokens'] += 1; continue
            selected.append({'id': key, 'messages': [{'role': 'user', 'content': text}], 'prompt_token_ids': q,
                             'source_row_id': row['row_id'], 'prompt_tokens': len(q)})
            chosen.add(key)
            if len(selected) == a.count: break
        fresh_all[workload] = [r['id'] for r in selected]
        remaining = len(items) - last - 1
        report[workload] = dict(source=SOURCES[workload] | {'path': str(SOURCES[workload]['path'])},
                                shuffled_candidates=len(items), historical_last_position=last,
                                inspected_after_historical=sum(skipped.values()) + len(selected),
                                positions_after_historical=remaining, selected=len(selected), skipped=dict(skipped),
                                prompt_tokens=dict(min=min([r['prompt_tokens'] for r in selected], default=None),
                                                   mean=(sum(r['prompt_tokens'] for r in selected) / len(selected)) if selected else None,
                                                   max=max([r['prompt_tokens'] for r in selected], default=None),
                                                   over_1024=sum(r['prompt_tokens'] > 1024 for r in selected)),
                                historical_confirmation_prompt_tokens=dict(
                                    mean=sum(len(r['prompt_token_ids']) for r in hist['confirmation']) / 128,
                                    over_1024=sum(len(r['prompt_token_ids']) > 1024 for r in hist['confirmation'])))
        name = OUTPUT[workload] if len(selected) == a.count else OUTPUT[workload].replace('.json', f'_PARTIAL_{len(selected)}.json')
        out = [{k: v for k, v in r.items() if k != 'prompt_tokens'} for r in selected]
        (HERE / 'data').mkdir(exist_ok=True)
        (HERE / 'data' / name).write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
        report[workload]['file'] = f'data/{name}'
        report[workload]['file_sha256'] = sha(HERE / 'data' / name)
        print(workload, len(selected), dict(skipped), flush=True)
    (HERE / 'data/cohort_provenance.json').write_text(json.dumps(dict(
        seed=SEED, builder='experiments/dflash_phase2_20260913/t4/upstream/experiments/auf_vllm/build_workload_manifests.py',
        max_prompt_tokens_both_families=MAX_PROMPT, qwen_tokenizer=a.qwen_tokenizer, llama_tokenizer=a.llama_tokenizer,
        qwen_tokenizer_sha256=sha(Path(a.qwen_tokenizer) / 'tokenizer.json'),
        exposure_index_sha256=sha(HERE / 'exposure/exposure_index.json'), workloads=report), indent=1) + '\n')


if __name__ == '__main__':
    main()
