#!/usr/bin/env python3
"""E2b collection wrapper: target rollouts (vLLM) + paired feature capture for T2 / CodeAlpaca.

Runs the ORIGINAL experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py, loaded from its original
path (so its own code_sha256 = sha(__file__) in the collection contract is the paper's), with its main() unchanged:
released frozen manifest (16,384 rows, selection seed 20260922), runtime-tokenizer gate, vLLM greedy BF16 seed 42,
4,096-token response cap, 8,192 context, 128 sequences, 8,192 batch tokens, no prefix cache, Transformers BF16 SDPA
teacher-forced target/source capture at the pinned five layers, 25% prompt/response positions (canonical capture code
experiments/paper_expansion_20260919/collect_missing.py::capture).

Rebound module-level names (nothing else):
  HERE            -> this package: outputs preflight_pair_collection/, pair_collection/, runtime_cache/;
                     full-collection release read from validation/pair_collection_T2_codealpaca_<key>_release.json
  artifact_paths  -> the ORIGINAL function, evaluated with HERE temporarily restored to the original folder, so the pinned
                     artifact list (it includes <original folder>/run_pair_collection.py) and therefore the whole collection
                     contract are byte-identical to the paper's (expected digest 61575f88..., reference/).
Added gate: execution_policy.json collection_preflight_authorized / collection_authorized (+ Slurm allocation).

Usage (from the node project root):  e2b_collect.py --stage {generate,capture} [--preflight]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2b_common import PKG, T24, load_original, provenance, require_policy  # noqa: E402

ORIGINAL = T24 / 'run_pair_collection.py'
collection = load_original(ORIGINAL, 'e2b_run_pair_collection')
ORIGINAL_HERE = collection.HERE              # the paper's own HERE (Path(__file__).resolve().parent of the original file)
_original_artifact_paths = collection.artifact_paths


def artifact_paths(case, pair):
    here = collection.HERE
    collection.HERE = ORIGINAL_HERE
    try:
        return _original_artifact_paths(case, pair)
    finally:
        collection.HERE = here


collection.artifact_paths = artifact_paths
collection.HERE = PKG
REBINDS = ['HERE -> package', 'artifact_paths -> original function with original HERE (contract identical to paper)']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['generate', 'capture'])
    ap.add_argument('--preflight', action='store_true')
    a = ap.parse_args()
    require_policy('collection_preflight_authorized' if a.preflight else 'collection_authorized')
    argv = [str(ORIGINAL), '--pair', 'T2', '--domain', 'codealpaca', '--stage', a.stage] + (['--preflight'] if a.preflight else [])
    provenance(f"collection_{a.stage}{'_preflight' if a.preflight else ''}", ORIGINAL, argv, REBINDS)
    sys.argv = argv
    collection.main()


if __name__ == '__main__':
    main()
