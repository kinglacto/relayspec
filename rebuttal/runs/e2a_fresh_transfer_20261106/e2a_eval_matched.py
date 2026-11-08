#!/usr/bin/env python3
"""E2a wrapper for the same-dataset cells: run the ORIGINAL matched-domain harness, unmodified, on the fresh
Chat / CodeAlpaca cohorts.

The harness file is loaded from its original repository path (so its recorded code_sha256 is the paper's), and
main() runs as is. Only these module-level names are rebound before main():
  HERE / BASE   -> rebuttal/runs/e2a_fresh_transfer_20261106/matched  (data/frozen with the fresh confirmation
                   file and byte-identical copies of the original warmup files; outputs; validation releases)
  checkpoint    -> the hash-verified backup of the same fitted checkpoint the paper evaluated
  guard         -> this package's execution_policy.json (T1 harness has none; the check is applied here)
Prompt rendering (incl. Llama date 22 Sep 2026), warmup, seeds, facade, T4 bridge, timer and cap are the harness's.

Usage: e2a_eval_matched.py --harness {t1,t2t4,seedext} <the harness's own CLI arguments>
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
MATCHED = PKG / 'matched'
B = Path('/home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments')
HARNESS = {
    't1': ROOT / 'experiments/dflash_matched_domain_20260922/evaluate_matched.py',
    't2t4': ROOT / 'experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py',
    'seedext': ROOT / 'experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/evaluate_matched.py',
}


def policy_guard(preflight):
    policy = json.loads((PKG / 'execution_policy.json').read_text())
    key = 'evaluation_preflight_authorized' if preflight else 'evaluation_authorized'
    if not policy.get(key, False):
        raise RuntimeError(f'{key} is false in {PKG.name}/execution_policy.json; not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Evaluation requires a recorded Slurm allocation')


def main():
    i = sys.argv.index('--harness'); name = sys.argv[i + 1]; del sys.argv[i:i + 2]
    path = HARNESS[name]
    spec = importlib.util.spec_from_file_location(f'matched_harness_{name}', path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.HERE = MATCHED
    if hasattr(mod, 'BASE'):
        mod.BASE = MATCHED
    if name == 't1':
        mod.checkpoint = lambda domain, seed: B / f'paper_expansion_20260919/fits/T1_subsetmatched_{domain}_{seed}_fivew/export/overrides.safetensors'
    elif name == 't2t4':
        mod.checkpoint = lambda pair, domain: B / f'dflash_matched_domain_t2_t4_20260923/fits/{pair}_subsetmatched_{domain}_20260922_fivew/export/overrides.safetensors'
    else:
        mod.checkpoint = lambda pair, domain, seed: B / f'dflash_matched_domain_seed_extension_t2_t4_20260924/fits/{pair}_subsetmatched_{domain}_{seed}_fivew/export/overrides.safetensors'
    mod.guard = policy_guard
    policy_guard('--preflight' in sys.argv)  # the T1 harness has no policy guard of its own
    mod.main()


if __name__ == '__main__':
    main()
