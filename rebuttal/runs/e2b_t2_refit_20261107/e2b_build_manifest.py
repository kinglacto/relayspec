#!/usr/bin/env python3
"""E2b: bind the completed T2/CodeAlpaca collection to the canonical fitter manifest.

Runs the ORIGINAL experiments/dflash_matched_domain_t2_t4_20260923/build_fit_manifest.py main() unchanged (complete
16,384-record generation and capture, every feature pair present, frozen cohort re-read, fraction 0.25,
prompt_response segment, subset_seed matched_codealpaca_20260922, identical qualification text).

Rebound module-level name: HERE -> this package (collection release from validation/, features from
pair_collection/T2/codealpaca/<key>/, output manifests/T2_matched_codealpaca.json). BASE is untouched: it was bound
at import to the original experiments/dflash_matched_domain_20260922 (frozen cohort, shipped by the E2b supplement tar).
Added gate: fit_preflight_authorized or fit_authorized (+ Slurm allocation).

Usage: e2b_build_manifest.py --for {preflight,full}
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2b_common import PKG, T24, load_original, provenance, require_policy  # noqa: E402

ORIGINAL = T24 / 'build_fit_manifest.py'
builder = load_original(ORIGINAL, 'e2b_build_fit_manifest')
builder.HERE = PKG
REBINDS = ['HERE -> package (BASE stays the original frozen-cohort folder)']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--for', dest='stage', required=True, choices=['preflight', 'full'])
    a = ap.parse_args()
    require_policy('fit_preflight_authorized' if a.stage == 'preflight' else 'fit_authorized')
    argv = [str(ORIGINAL), '--pair', 'T2', '--domain', 'codealpaca']
    provenance(f'build_manifest_{a.stage}', ORIGINAL, argv, REBINDS)
    sys.argv = argv
    builder.main()


if __name__ == '__main__':
    main()
