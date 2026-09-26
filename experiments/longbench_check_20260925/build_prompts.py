#!/usr/bin/env python3
"""Build the LongBench input-length buckets (CPU only; launches nothing).

Source: zai-org/LongBench (formerly THUDM/LongBench) data.zip at revision
5e628be450b7e67fb7ae6e201bd6d8f7056f7672 -> sources/{d}.jsonl and sources/{d}_e.jsonl for
d in hotpotqa, qasper, gov_report, multifieldqa_en (LongBench and LongBench-E records, merged by _id).
Prompt: the official LongBench template sources/dataset2prompt.json (github THUDM/LongBench,
LongBench/config) formatted with the record's context/input, as ONE user turn, rendered with the
Qwen3 chat template, add_generation_prompt=True, enable_thinking=False (Qwen3-4B tokenizer).
No truncation: a record belongs to a bucket by its full rendered prompt length in Qwen tokens:
    b2k_4k  [2048, 4096)   b4k_8k  [4096, 8192)   b8k_16k [8192, 16384)
Per bucket 8 records per dataset (4 x 8 = 32), taken in SHA-256("20260925:<dataset>:<_id>") order.
Two warmup prompts (not in any bucket; one ~2-4K qasper, one 8-16K hotpotqa) are stored separately.
Outputs: data/longbench_buckets.json (96 rows), data/warmup.json (2 rows), data/provenance.json.
"""
import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOKENIZER = ROOT / 'model_staging/dflash_qwen3_4b/target'
DATASETS = ['hotpotqa', 'qasper', 'gov_report', 'multifieldqa_en']
BUCKETS = {'b2k_4k': (2048, 4096), 'b4k_8k': (4096, 8192), 'b8k_16k': (8192, 16384)}
PER_DATASET = 8
SEED = '20260925'
REVISION = '5e628be450b7e67fb7ae6e201bd6d8f7056f7672'
DATA_ZIP_SHA = 'cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    templates = json.loads((HERE / 'sources/dataset2prompt.json').read_text())
    maxlen = json.loads((HERE / 'sources/dataset2maxlen.json').read_text())
    rows, warm, counts, sources = [], [], {}, {}
    for d in DATASETS:
        pool = {}
        for name in (f'{d}.jsonl', f'{d}_e.jsonl'):
            path = HERE / 'sources' / name
            if not path.exists(): continue
            sources[name] = sha(path)
            for line in path.read_text().splitlines():
                r = json.loads(line)
                pool.setdefault(r['_id'], dict(r, source_file=name))
        by_bucket = {b: [] for b in BUCKETS}
        for _id, r in pool.items():
            text = templates[d].format(context=r['context'], input=r['input'])
            messages = [{'role': 'user', 'content': text}]
            ids = tok.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)
            for b, (lo, hi) in BUCKETS.items():
                if lo <= len(ids) < hi:
                    by_bucket[b].append(dict(id=f'longbench/{d}/{_id}', dataset=d, bucket=b, source_file=r['source_file'],
                                             source_id=_id, lb_length_words=r.get('length'), answers=r.get('answers'),
                                             longbench_max_gen=maxlen[d], messages=messages, prompt_token_ids=ids,
                                             prompt_tokens=len(ids)))
        counts[d] = {b: len(v) for b, v in by_bucket.items()}
        for b, cand in by_bucket.items():
            cand.sort(key=lambda x: hashlib.sha256(f"{SEED}:{d}:{x['source_id']}".encode()).digest())
            assert len(cand) >= PER_DATASET + 1, (d, b, len(cand))
            rows += cand[:PER_DATASET]
            if (d, b) in {('qasper', 'b2k_4k'), ('hotpotqa', 'b8k_16k')}: warm.append(cand[PER_DATASET])
    assert len(rows) == len(BUCKETS) * len(DATASETS) * PER_DATASET and len({r['id'] for r in rows}) == len(rows)
    assert not {r['id'] for r in warm} & {r['id'] for r in rows}
    (HERE / 'data').mkdir(exist_ok=True)
    (HERE / 'data/longbench_buckets.json').write_text(json.dumps(rows, ensure_ascii=False) + '\n')
    (HERE / 'data/warmup.json').write_text(json.dumps(warm, ensure_ascii=False) + '\n')
    stats = {b: dict(n=sum(r['bucket'] == b for r in rows),
                     min=min(r['prompt_tokens'] for r in rows if r['bucket'] == b),
                     mean=sum(r['prompt_tokens'] for r in rows if r['bucket'] == b) / sum(r['bucket'] == b for r in rows),
                     max=max(r['prompt_tokens'] for r in rows if r['bucket'] == b)) for b in BUCKETS}
    (HERE / 'data/provenance.json').write_text(json.dumps(dict(
        dataset='zai-org/LongBench (THUDM/LongBench)', revision=REVISION, data_zip_sha256=DATA_ZIP_SHA,
        source_files_sha256=sources, templates='sources/dataset2prompt.json (THUDM/LongBench main, LongBench/config)',
        templates_sha256=sha(HERE / 'sources/dataset2prompt.json'), tokenizer=str(TOKENIZER.relative_to(ROOT)),
        tokenizer_sha256=sha(TOKENIZER / 'tokenizer.json'), chat_template='Qwen3, add_generation_prompt, enable_thinking=False',
        truncation=None, buckets=BUCKETS, per_dataset_per_bucket=PER_DATASET, order_key=f'sha256("{SEED}:<dataset>:<_id>")',
        eligible_counts=counts, bucket_prompt_tokens=stats, warmup_ids=[r['id'] for r in warm],
        buckets_sha256=sha(HERE / 'data/longbench_buckets.json'), warmup_sha256=sha(HERE / 'data/warmup.json')), indent=1) + '\n')
    print(json.dumps(stats), counts)


if __name__ == '__main__':
    main()
