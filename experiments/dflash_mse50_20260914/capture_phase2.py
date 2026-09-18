"""Reuse dense target features and replay saved IDs through the source teacher."""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = HERE.parent / 'dflash_phase2_20260913'
sys.path.insert(0, str(P))
from common import config, path, put, digest, revision, require_same_tokens
from data import Cache
sys.path.insert(0, str(HERE))
from sampling import select_positions
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pair', required=True, choices=['T1', 'T2', 'T3'])
    p.add_argument('--segment', required=True, choices=['response', 'prompt_response'])
    p.add_argument('--examples', type=int, required=True)
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--preflight', action='store_true')
    a = p.parse_args()
    c = config(P / f'configs/{a.pair}.json')
    require_same_tokens(c)
    cache = Cache(c, a.examples)
    root = HERE / 'cache' / a.segment / a.pair
    gate = HERE / 'validation' / f'{a.pair}_{a.segment}_approved.json'
    if not a.preflight and not gate.exists():
        raise RuntimeError('Representative capture and training audit must pass before full extraction')
    indices = list(range(a.worker, len(cache.rows), a.workers))
    if a.preflight:
        # Cohort lengths permit boundary cases without loading the dense corpus.
        key = lambda i: cache.rows[i].get('response_length', cache.rows[i].get('length', 0))
        indices = sorted(set(list(range(min(8,len(cache.rows))))+[min(indices, key=key), max(indices, key=key), indices[-1]]))
        root = HERE / 'validation' / a.segment / a.pair
    root.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModel
    model = AutoModel.from_pretrained(path(c['source_model']), torch_dtype=torch.bfloat16,
                                     attn_implementation='sdpa', local_files_only=True).cuda().eval()
    stats = []
    start = time.perf_counter()
    with torch.inference_mode():
        for i in indices:
            row = cache.load(i)
            ids = row['full_ids']
            assert digest(ids) == row['token_hash']
            pos = select_positions(row['token_hash'], row['prompt_length'], len(ids), a.segment)
            if not pos:
                raise ValueError('No eligible MSE positions')
            dest = root / (digest(row['id']) + '.pt')
            if dest.exists():
                old = torch.load(dest, weights_only=True, mmap=True)
                assert old['positions'] == pos and old['token_hash'] == row['token_hash']
                assert old['contract_sha256'] == revision(c)
                continue
            # Also reproduce all previous sampled labels as a backend/position check.
            combined = sorted(set(pos) | set(row['positions']))
            output = model(input_ids=torch.tensor([ids], device='cuda'), use_cache=False,
                           output_hidden_states=True)
            source = torch.cat([output.hidden_states[l + 1][0, combined]
                                for l in c['source_layers']], -1).cpu()
            del output
            index = {p: j for j, p in enumerate(combined)}
            previous = source[[index[p] for p in row['positions']]].float()
            reference = row['paired_source'].float()
            relative = float((previous-reference).norm()/reference.norm().clamp_min(1e-9))
            selected = source[[index[p] for p in pos]].contiguous()
            target = row['target_context'][pos].clone().contiguous()
            assert torch.isfinite(selected).all() and torch.isfinite(target).all()
            payload = {k: row[k] for k in ('id', 'token_hash', 'contract_sha256')}
            payload.update(positions=pos, paired_source=selected, paired_target=target,
                           segment=a.segment, fraction=.5, seed=42,
                           prompt_length=row['prompt_length'], sequence_length=len(ids),
                           previous_source_relative_error=relative)
            tmp = dest.with_suffix('.tmp')
            torch.save(payload, tmp)
            tmp.replace(dest)
            stats.append({'id': row['id'], 'positions': len(pos), 'length': len(ids),
                          'prompt_length': row['prompt_length'], 'previous_source_relative_error': relative})
            put(root / f'progress_{a.worker}.json', {'completed_this_attempt':len(stats),
                                                   'elapsed_seconds':time.perf_counter()-start})
    put(root / f'worker_{a.worker}.json', {'complete':True, 'examples':len(indices),
                                        'generated_tokens':0, 'comparisons':stats,
                                        'seconds':time.perf_counter()-start,
                                        'contract_sha256':revision(c)})


if __name__ == '__main__':
    main()
