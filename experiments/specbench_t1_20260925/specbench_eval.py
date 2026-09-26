#!/usr/bin/env python3
"""Thin wrapper: run the UNCHANGED canonical evaluator on one 128-row Spec-Bench T1 shard.

experiments/paper_expansion_20260919/evaluate.py is imported and its main() is executed as is, exactly as
experiments/fresh_cohort_20260925/fresh_eval.py does.  Only four module-level names are rebound:
  resolve_case     -> the canonical T1 case with 'eval' swapped to the selected Spec-Bench shard file
                      (target, drafts, layers, tokenizer and the canonical T1 warmup.json are unchanged)
  HERE             -> this folder: preflight_eval/<key>/part0.json, evaluations/<key>/part0.json,
                      validation/eval_<key>_release.json
  execution_guard  -> reads this folder's execution_policy.json (+ Slurm allocation check)
  source_hashes    -> canonical hashes plus the sha256 of this wrapper and cohort_selection.json
Generation, seed 0, the two 64-token warmups, the CUDA-synchronized timer, the 2,048-token cap, natural EOS,
BF16 SDPA, the source E/H facade for mapped and the pass-in-contract rule are identical to Table 1.

The only extra CLI argument is `--shard K` (0..3), consumed here before the canonical parser runs; the shard
is recorded in the contract through case['eval'] and eval_sha.  The canonical parser requires `--task`; it is
passed as `chat` (a placeholder: the case/contract carries no task field once 'eval' is swapped).
  specbench_eval.py --shard K --pair T1 --task chat --method {ar,native,mapped} [--checkpoint X]
                    --temperature 0 --timing-pass R [--preflight]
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

SELECTION = read(HERE / 'cohort_selection.json')  # {"shards": [<repo-relative shard files>], ...}
_canonical_case = canonical.resolve_case
_canonical_hashes = canonical.source_hashes


def _pop_shard(argv):
    if '--shard' not in argv:
        raise SystemExit('specbench_eval.py requires --shard K')
    i = argv.index('--shard')
    k = int(argv[i + 1])
    del argv[i:i + 2]
    if not 0 <= k < len(SELECTION['shards']):
        raise SystemExit(f'--shard must be in 0..{len(SELECTION["shards"]) - 1}')
    return k


SHARD = _pop_shard(sys.argv) if __name__ == '__main__' else None


def resolve_case(a):
    if a.pair != 'T1' or a.task != SELECTION['task_placeholder']:
        raise RuntimeError('Spec-Bench package exists only for --pair T1 --task chat (placeholder)')
    case = _canonical_case(a)
    case['eval'] = SELECTION['shards'][SHARD]
    return case


def execution_guard(preflight=False):
    policy = read(HERE / 'execution_policy.json')
    key = 'evaluation_preflight_authorized' if preflight else 'evaluation_authorized'
    if not policy.get(key, False):
        raise RuntimeError(f'{key} is false in {HERE.name}/execution_policy.json; not released')
    if preflight and SHARD != SELECTION['preflight_shard']:
        raise RuntimeError('bounded preflight is defined on the preflight shard only')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU work requires a recorded Slurm allocation.')


def source_hashes():
    return dict(_canonical_hashes(), **{'specbench_t1_20260925/specbench_eval.py': sha(__file__),
                                        'specbench_t1_20260925/cohort_selection.json': sha(HERE / 'cohort_selection.json')})


canonical.resolve_case = resolve_case
canonical.HERE = HERE
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes

if __name__ == '__main__':
    canonical.main()
