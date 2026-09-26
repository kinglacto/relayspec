#!/usr/bin/env python3
"""Recapture deleted T1 same-domain features from retained rollouts only."""

from __future__ import annotations

import argparse
import sys

from common import ROOT, guard


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    args = parser.parse_args()
    # Recapture is part of the full stage and remains blocked while the full
    # solver policy is false. It never calls the rollout-generation stage.
    guard("solve", preflight=False)
    package = ROOT / "experiments/dflash_matched_domain_20260922"
    sys.path.insert(0, str(package))
    from run_collection import run_capture
    run_capture(args.domain, preflight=False)


if __name__ == "__main__":
    main()
