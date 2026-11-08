#!/usr/bin/env python3
"""E7 stage A (CPU): exact memo of the canonical shared-text-prefix alignment for the NEW pair T5 (Llama-3.2-3B target
rollouts, Qwen3-4B source tokenizer). The paper's final working T4 path (dflash_matched_domain_t2_t4_20260923:
build_t4_alignment_cache.py -> audit -> capture_t4_cached.py), as reused by E3:
  * the computation is the UNCHANGED build_t4_alignment_cache.work() (upstream aligned_blocks with prompt_length=1 and
    candidate_positions=range(1, len(ids)-1)) writing through the UNCHANGED t4_alignment_cache memo (gzip JSON keyed
    by sha256(ids, pin); write-then-readback equality);
  * package-local: t4c.HERE / t4c.folder -> this package's T5 capture folder (rebound in the parent and in every spawned
    worker); the memo pin descriptor_t5() has the fields of t4_alignment_cache.descriptor() computed from configs/T5.json
    (the original reads configs/T4.json, i.e. the Llama-3.1-8B tokenizer files); the worker initialiser sets the
    builder's tokenizer globals from configs/T5.json instead of builder.init() (which reads T4.json); sharding by
    int(stem,16) % shard_count exactly as the original; a ValueError raised by aligned_blocks for one record is recorded
    (the record is then ineligible; README 2.3 stop rule) instead of aborting the shard.

  e7_align.py --stage preflight [--workers 2]
  e7_align.py --stage full --shard-index K --shard-count 16 [--workers 2]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.metadata
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402

sys.path.insert(0, str(E.T2T4))
import t4_alignment_cache as t4c  # noqa: E402
import build_t4_alignment_cache as builder  # noqa: E402  (work() reused unchanged)


def generation_folder():
    rel = sorted((HERE / 'validation').glob(f'pair_collection_{E.GEN_PAIR}_{E.DOMAIN}_*_release.json'))
    assert len(rel) == 1, rel
    r = E.read(rel[0])
    assert r['passed'] and r['manual_audit']
    return HERE / 'pair_collection' / E.GEN_PAIR / E.DOMAIN / r['contract']


def t5_folder(domain=E.DOMAIN):
    assert domain == E.DOMAIN
    return generation_folder() / 'capture_T5'


def rebind():
    t4c.HERE = HERE
    t4c.folder = t5_folder
    builder.HERE = HERE


rebind()


def descriptor_t5():
    """Same fields as t4_alignment_cache.descriptor(), from configs/T5.json (target Llama-3.2-3B, source Qwen3-4B)."""
    cfg = E.config('T5')
    files = {}
    for role in ['target_model', 'source_model']:
        base = E.ROOT / cfg[role]
        for pattern in ['*.json', '*.model', '*.txt', '*.jinja']:
            for f in base.glob(pattern):
                if f.is_file():
                    files[str(f.relative_to(E.ROOT))] = t4c.file_sha(f)
    return dict(domain=E.DOMAIN, collection_contract=generation_folder().name, tokenizer_files=files,
                alignment_sha=t4c.file_sha(E.PHASE2 / 't4/upstream/experiments/handoff_transfer/cross/alignment.py'),
                versions={k: importlib.metadata.version(k) for k in ['transformers', 'tokenizers']}, prompt_length=1, block_size=16,
                candidate_positions='range(1,len(target_ids)-1)', pair='T5')


def init_worker(pin):
    rebind()
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    from transformers import AutoTokenizer
    sys.path.insert(0, str(E.PHASE2 / 't4/upstream'))
    from experiments.handoff_transfer.cross.alignment import aligned_blocks
    cfg = E.config('T5')
    builder.SOURCE = AutoTokenizer.from_pretrained(E.ROOT / cfg['source_model'], local_files_only=True)
    builder.TARGET = AutoTokenizer.from_pretrained(E.ROOT / cfg['target_model'], local_files_only=True)
    builder.ALIGN, builder.PIN, builder.DOMAIN = aligned_blocks, pin, E.DOMAIN


def run_one(name):
    row = json.loads(Path(name).read_text())
    if row['full_ids'] != row['prompt_token_ids'] + row['output_ids']:
        raise RuntimeError(f'Rollout concatenation broken: {name}')
    try:
        return builder.work(name)
    except ValueError as error:
        return {'id': row['id'], 'cached': False, 'tokens': len(row['full_ids']), 'alignment_error': f'{type(error).__name__}: {error}'}


def bind_memo_reader(gen):
    """capture_t4_cached.py semantics for the full T5 capture: aligned_blocks -> exact memo reader (released pin)."""
    pin = t4c.digest(descriptor_t5())
    rel = E.require_release('T5_alignment_full_release.json', pin=pin, collection_contract=gen.name)
    sys.path.insert(0, str(E.PHASE2 / 't4/upstream'))
    from experiments.handoff_transfer.cross import alignment

    def cached(ids, prompt_length, source_tokenizer, target_tokenizer, block_size=16, candidate_positions=None):
        assert prompt_length == 1 and list(candidate_positions) == list(range(1, len(ids) - 1))
        return t4c.read_cache(E.DOMAIN, ids, pin)
    alignment.aligned_blocks = cached
    return dict(pin=pin, alignment_release=rel.get('audit_sha256'), ineligible=rel.get('ineligible', []))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', required=True, choices=['preflight', 'full'])
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--shard-count', type=int, default=1)
    a = p.parse_args()
    E.verify_pins()
    E.guard('alignment_preflight_authorized' if a.stage == 'preflight' else 'alignment_authorized')
    if not (1 <= a.workers <= int(os.environ.get('SLURM_CPUS_PER_TASK', '2')) and 0 <= a.shard_index < a.shard_count):
        raise RuntimeError('Invalid worker/shard request')
    gen = generation_folder()
    summary = E.read(gen / 'generation_summary.json')
    if not (summary.get('complete') and not summary.get('preflight') and summary.get('records') == E.COUNT and summary.get('contract') == gen.name):
        raise RuntimeError(f'Generation incomplete: {summary}')
    t5_folder().mkdir(parents=True, exist_ok=True)
    pin = t4c.digest(descriptor_t5())
    files = sorted(gen.glob('rollouts/*.json'))
    if len(files) != E.COUNT:
        raise RuntimeError(f'expected {E.COUNT} rollouts, found {len(files)}')
    if a.stage == 'preflight':
        ranked = sorted(files, key=lambda f: (len(json.loads(f.read_text())['full_ids']), f.name))
        files = [ranked[round(i * (len(ranked) - 1) / 3)] for i in range(4)]
    else:
        E.require_release('T5_alignment_preflight_release.json', pin=pin)
        files = [f for f in files if int(f.stem, 16) % a.shard_count == a.shard_index]
    start, rows = time.perf_counter(), []
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context('spawn'),
                                                initializer=init_worker, initargs=(pin,)) as pool:
        for row in pool.map(run_one, map(str, files), chunksize=1):
            rows.append(row)
            if len(rows) % 128 == 0:
                print('aligned', len(rows), '/', len(files), flush=True)
    errors = [r for r in rows if 'alignment_error' in r]
    report = dict(complete=True, preflight=a.stage == 'preflight', pin=pin, descriptor=descriptor_t5(), collection_contract=gen.name,
                  job_id=os.environ['SLURM_JOB_ID'], records=len(files), seconds=time.perf_counter() - start, workers=a.workers,
                  shard_index=a.shard_index, shard_count=a.shard_count, alignment_errors=errors,
                  newly_computed=sum(bool(not r['cached'] and 'alignment_error' not in r) for r in rows), reused=sum(bool(r['cached']) for r in rows),
                  builder_sha256=E.sha(E.T2T4 / 'build_t4_alignment_cache.py'), helper_sha256=E.sha(E.T2T4 / 't4_alignment_cache.py'),
                  wrapper_sha256=E.sha(__file__), rows=rows if a.stage == 'preflight' else None, record_ids=[r['id'] for r in rows])
    tag = 'preflight' if a.stage == 'preflight' else f'shard{a.shard_index}of{a.shard_count}'
    out = E.node_report(f'alignment/T5_alignment_{tag}.json', report)
    print(out, 'records', len(rows), 'errors', len(errors), flush=True)


if __name__ == '__main__':
    main()
