#!/usr/bin/env python3
"""Thin wrapper: run the UNCHANGED canonical evaluator for temperature-1 autoregressive (AR) decoding
on the five LoRA-fine-tuned targets of ICLR_v2 Table 2 (tab:main).

experiments/paper_expansion_20260919/evaluate.py is imported and its main() is executed as is; it
already supports --method ar --temperature 1 (block size 1, same sampler, seed reset per prompt, top-p 1,
top-k 0, 2,048-token cap, BF16 SDPA, two 64-token warmups, CUDA-synchronized generation timer).
Only three module-level names are rebound before main() runs:
  HERE             -> this folder, so outputs/releases live here, never in paper_expansion
  execution_guard  -> reads this folder's execution_policy.json (+ Slurm allocation check)
  source_hashes    -> canonical hashes plus the sha256 of this wrapper (recorded in contract)
The case (target, adapter, tokenizer, 128-prompt eval file, warmup file) is the canonical LoRA case
of the sampled Table 2 rows (resolve_case with --size/--domain), unchanged.
Usage: ar_eval.py --size {4b,8b} --domain D --method ar --temperature 1 --timing-pass 0 [--preflight]
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPANSION = ROOT / 'experiments/paper_expansion_20260919'
sys.path.insert(0, str(EXPANSION))
import evaluate as canonical  # noqa: E402  (performs `from common import *`)
from common import read, sha  # noqa: E402

_canonical_hashes = canonical.source_hashes
CELLS = {('4b', 'math'), ('4b', 'kicad'), ('4b', 'nanocoder'), ('8b', 'math'), ('8b', 'codealpaca')}


def execution_guard(preflight=False):
    policy = read(HERE / 'execution_policy.json')
    key = 'evaluation_preflight_authorized' if preflight else 'evaluation_authorized'
    if not policy.get(key, False):
        raise RuntimeError(f'{key} is false in {HERE.name}/execution_policy.json; not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU work requires a recorded Slurm allocation.')
    args = sys.argv[1:]
    get = lambda f: args[args.index(f) + 1] if f in args else None
    if get('--method') != 'ar' or get('--temperature') not in ('1', '1.0') or '--pair' in args \
            or (get('--size') or '4b', get('--domain')) not in CELLS:
        raise RuntimeError('this package runs only temperature-1 AR on the five Table 2 LoRA targets')


def source_hashes():
    return dict(_canonical_hashes(), **{'ar_t1_lora_20260926/ar_eval.py': sha(__file__)})


canonical.HERE = HERE
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes

if __name__ == '__main__':
    canonical.main()
