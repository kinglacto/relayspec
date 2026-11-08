#!/usr/bin/env python3
"""L1b evaluation wrapper: L1's evaluation wrapper (rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py, imported
unchanged from L1's folder) around the UNCHANGED canonical evaluator experiments/paper_expansion_20260919/evaluate.py
(the code of every Table 2 / Table 21 4B LoRA-target cell, of L1 and of L4's on-task cells), run via its own main().

  python rebuttal/runs/l1b_lowrank_maps_20261107/l1b_eval.py --split {test,dev} --domain {math,kicad,nanocoder} \
      --method {mapped,native} [--checkpoint <fit>/export/model.safetensors] --temperature 0 --timing-pass P \
      [--workers 2 --worker 0 (dev only, required)] [--preflight]

L1's l1_eval module is loaded (it imports evaluate.py and rebinds resolve_case / HERE / execution_guard /
source_hashes for L1); its --split parsing (_pop_split) and its case resolution are used unchanged:
  test: the canonical 4B case (128 Table-2 prompts) = L1's test case = L4's on-task case;
  dev:  L1's frozen 64-prompt dev split (rows[0::2] of L1's data/dev/<d>_dev.json; 'l1_split': 'dev').
This wrapper then rebinds only:
  HERE            -> this package (evaluations/, preflight_eval/, validation/eval_<key>_release.json)
  execution_guard -> this package's policy (eval_preflight / eval_dev / eval_test / s2_eval / ref_eval) + Slurm check
  source_hashes   -> L1's code map (canonical + l1/l1_eval.py + L1 dev files) + l1b/l1b_eval.py
So an L1b contract equals L1's audited contract of the same (target, split, method) except checkpoint_sha,
timing_pass and the one code entry l1b/l1b_eval.py (audited at gate G2, l1b_audit_evals.py --stage preflight).
Cap 2,048, greedy, BF16 SDPA, seed 0, warmup, timer: the evaluator's own.

Allowed checkpoints: this package's fit-preflight exports (--preflight only); this package's subset-43 sweep fits
(dev); this package's stage-1/stage-2 fits (test); L1's subset-43 sweep fits at LR 1e-4 of the default-LR readout
cells (test, README 2.7). The policy key follows the checkpoint (stage-1 test, s2 test, ref test).
"""
import os
import re
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1b import (PKG_REL, L1_REL, L1, REF_CELLS, verify_pins, load_l1, read, sha)  # noqa: E402

REF_RUNS = {f'{L1_REL}/fits/4b_{d}_subset43_{k}_lr1e-4/export/model.safetensors' for d, k in REF_CELLS}


def checkpoint_cell(split, checkpoint, preflight):
    """Which policy key governs this run; refuses checkpoints outside the pre-registered sets."""
    if checkpoint is None:
        return 'eval_preflight_authorized' if preflight else f'eval_{split}_authorized'
    if preflight:
        if not re.fullmatch(rf'{PKG_REL}/preflight/4b_[a-z]+_subset43_[a-z0-9_]+_lr1e-3/export/model.safetensors', checkpoint):
            raise SystemExit(f'preflight checkpoint {checkpoint} is not an L1b fit-preflight export')
        return 'eval_preflight_authorized'
    if checkpoint in REF_RUNS:
        if split != 'test':
            raise SystemExit('the default-LR readout is a test evaluation')
        return 'ref_eval_authorized'
    m = re.fullmatch(rf'{PKG_REL}/fits/4b_[a-z]+_subset(43|44)_[a-z0-9_]+_lr[0-9e-]+(_n\d+)?/export/model.safetensors', checkpoint)
    if not m:
        raise SystemExit(f'checkpoint {checkpoint} is not an L1b fit or a default-LR readout fit')
    if m.group(2):
        if split != 'test' or m.group(1) != '43':
            raise SystemExit('stage-2 fits are evaluated on the test split only')
        return 's2_eval_authorized'
    if split == 'dev' and m.group(1) != '43':
        raise SystemExit('dev selection uses the subset-43 sweep fits only')
    return f'eval_{split}_authorized'


def install(l1_eval, split, key):
    """Rebind L1's rebinding of the canonical evaluator (HERE, guard, source_hashes); returns the evaluator module."""
    l1_eval.SPLIT = split                    # read by L1's resolve_case (dev: L1's dev file + 'l1_split')
    canonical = l1_eval.canonical
    assert canonical.resolve_case is l1_eval.resolve_case     # L1's case resolution stays bound (not rebound here)
    l1_hashes = l1_eval.source_hashes                         # L1's code map function (l1_eval's own global, never rebound)

    def execution_guard(preflight=False):
        if not read(PKG / 'execution_policy.json').get(key, False):
            raise RuntimeError(f'{key} is false in {PKG.name}/execution_policy.json; not released')
        if not os.environ.get('SLURM_JOB_ID'):
            raise RuntimeError('GPU work requires a recorded Slurm allocation.')

    def source_hashes():
        return dict(l1_hashes(), **{'l1b/l1b_eval.py': sha(__file__)})

    canonical.HERE = PKG
    canonical.execution_guard = execution_guard
    canonical.source_hashes = source_hashes
    return canonical


def load():
    verify_pins(('l1_node',))
    l1_eval = load_l1('l1_eval', 'l1_l1_eval')
    assert Path(l1_eval.__file__).resolve() == (L1 / 'l1_eval.py').resolve()
    return l1_eval


def main():
    l1_eval = load()
    split = l1_eval._pop_split()             # L1's argument rules (dev: --workers 2 --worker 0; no dev preflight)
    checkpoint = sys.argv[sys.argv.index('--checkpoint') + 1] if '--checkpoint' in sys.argv else None
    key = checkpoint_cell(split, checkpoint, '--preflight' in sys.argv)
    load_l1('pinned', 'l1_pinned').verify('eval')
    install(l1_eval, split, key).main()


if __name__ == '__main__':
    main()
