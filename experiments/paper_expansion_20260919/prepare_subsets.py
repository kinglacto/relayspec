"""Bind source-selected question cohorts to caches; never sample from cache coverage."""
import argparse
import hashlib
from common import *

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--domain', required=True)
    p.add_argument('--size', choices=['4b','8b'], default='4b')
    p.add_argument('--pool', required=True)
    p.add_argument('--selected-prompts', required=True, nargs='+',
                   help='Source-prompt manifests prepared independently of feature-cache availability')
    p.add_argument('--eval', required=True)
    p.add_argument('--tokenizer', required=True)
    p.add_argument('--examples', type=int, default=4096)
    p.add_argument('--seeds', type=int, nargs='+', default=[43,44])
    a = p.parse_args()
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(2)
    pool = read(resolve(a.pool))
    # Existing scaling manifests may repeat records to reach 16k presentations.
    unique = {}
    for e in pool['items']:
        key = e['prompt_hash']
        unique.setdefault(key, e)
    selected = {read(resolve(p))['subset_seed']: (p, read(resolve(p))) for p in a.selected_prompts}
    if len(selected) != len(a.selected_prompts) or set(selected) != set(a.seeds):
        raise RuntimeError('Provide exactly one source-prompt manifest for each requested seed')
    tok = AutoTokenizer.from_pretrained(resolve(a.tokenizer), local_files_only=True)
    evaluations = read(resolve(a.eval))
    assert len(evaluations) == 128
    eval_ids = {r.get('group_id', r.get('id')) for r in evaluations}
    eval_hashes = set()
    for row in evaluations:
        ids = tok.apply_chat_template(row['messages'], tokenize=True,
                                      return_dict=False, add_generation_prompt=True, enable_thinking=False)
        eval_hashes.add(hashlib.sha256(json.dumps(ids).encode()).hexdigest())
    manifests = []
    for seed in a.seeds:
        prompt_path, source = selected[seed]
        assert source['schema'] == 'source_prompts_only'
        assert source['scope'] == f'{a.size}_{a.domain}'
        assert source['pool_unique'] > a.examples and source['examples'] == a.examples
        assert source['new_vs_original'] > 0 and len(source['rows']) == a.examples
        hashes = [hashlib.sha256(json.dumps(tok.apply_chat_template(
            r['messages'], tokenize=True, return_dict=False, add_generation_prompt=True,
            enable_thinking=False)).encode()).hexdigest() for r in source['rows']]
        absent = [h for h in hashes if h not in unique]
        if absent:
            raise RuntimeError(f'{len(absent)} selected questions lack compatible cached features; '
                               'collect those records, do not resample from available caches')
        items = [unique[h] for h in hashes]
        assert len({e['prompt_hash'] for e in items}) == a.examples
        assert not eval_hashes.intersection(hashes), 'Train/eval prompt-token overlap'
        assert not eval_ids.intersection(e['id'] for e in items), 'Train/eval ID overlap'
        missing = [e['path'] for e in items if not resolve(e['path']).is_file()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} selected feature records missing: {missing[:2]}')
        # Validate every selected record's identity, segment and tensor shape. CPU only;
        # mmap touches metadata and small token arrays, not all feature payloads.
        by_path = {}
        for e in items:
            by_path.setdefault(e['path'], []).append(e)
        for path, entries in by_path.items():
            shard = torch.load(resolve(path), mmap=True, weights_only=True, map_location='cpu')
            for e in entries:
                row = shard['rows'][e['row']]
                h = shard['features'][e['row']]
                assert row['group_id'] == e['id']
                assert hashlib.sha256(json.dumps(row['prompt_token_ids']).encode()).hexdigest() == e['prompt_hash']
                assert row['full_ids'][:len(row['prompt_token_ids'])] == row['prompt_token_ids']
                if 'output_ids' in row:
                    assert row['full_ids'] == row['prompt_token_ids'] + row['output_ids']
                assert h.shape[0] == len(row['full_ids']) and h.shape[1] == (12800 if a.size=='4b' else 20480)
                assert e['length'] == min(len(row['full_ids']), len(row['prompt_token_ids']) + 4096)
                assert e['length'] > len(row['prompt_token_ids']) + 1
        m = dict(domain=a.domain, size=a.size, subset_seed=seed, initialization_seed=42,
                 shuffle_seed=42, anchor_seed=42, presentations=len(items),
                 unique_examples=len(items), response_cap=4096, items=items,
                 cache_pool_sha256=sha(resolve(a.pool)), eligible_unique=source['pool_unique'],
                 selected_prompt_sha256=sha(resolve(prompt_path)),
                 original_prompt_overlap=source['original_overlap'],
                 new_vs_original=source['new_vs_original'],
                 selection=source['selection'],
                 eval_sha256=sha(resolve(a.eval)), eval_id_overlap=0, eval_token_overlap=0,
                 schema='dense_lora_features',
                 source_manifest=str(a.pool))
        m['contract'] = digest(m)
        write(HERE/'manifests'/f'{a.size}_{a.domain}_subset{seed}.json', m)
        manifests.append(m)
        print(a.domain, seed, len(items), 'validated', flush=True)
    write(HERE/'validation'/f'{a.size}_{a.domain}_subsets.json', dict(
        passed=True, unique_pool=manifests[0]['eligible_unique'], subset_size=a.examples,
        overlap=len({e['prompt_hash'] for e in manifests[0]['items']} &
                    {e['prompt_hash'] for e in manifests[-1]['items']}),
        manifests=[m['contract'] for m in manifests], eval_sha256=sha(resolve(a.eval))))

if __name__ == '__main__':
    main()
