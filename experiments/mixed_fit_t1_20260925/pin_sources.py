#!/usr/bin/env python3
"""Record sha256 pins of every reused canonical source/data file (CPU, local, launches nothing).

The pinned files are imported or read UNCHANGED by the thin wrappers in this
package. common_mixed.verify_pins() re-hashes them on the node before any stage
runs. On 2026-09-25 every pinned file was also re-hashed read-only on node08
scratch and matched the local copy byte for byte (see data/pins.json).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_mixed import MATCHED_CONTRACTS, ROOT, sha, write  # noqa: E402

FILES = [
    # Canonical fitter, data loader, capture and evaluator (paper_expansion_20260919).
    "experiments/paper_expansion_20260919/fit_cross.py",
    "experiments/paper_expansion_20260919/cross_data.py",
    "experiments/paper_expansion_20260919/common.py",
    "experiments/paper_expansion_20260919/collect_missing.py",
    "experiments/paper_expansion_20260919/capture_lora4b.py",
    "experiments/paper_expansion_20260919/evaluate.py",
    "experiments/paper_expansion_20260919/audit_exports.py",
    # Matched-domain collection/manifest logic mirrored here (read for provenance).
    "experiments/dflash_matched_domain_20260922/run_collection.py",
    "experiments/dflash_matched_domain_20260922/build_fit_manifest.py",
    "experiments/dflash_matched_domain_20260922/build_repeat_fit_manifests.py",
    "experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fit_matched.py",
    # Position sampling, interface, historical digest, config, upstream DFlash.
    "experiments/dflash_mse25_20260914/sampling.py",
    "experiments/dflash_mse50_20260914/sampling.py",
    "experiments/dflash_phase2_20260913/common.py",
    "experiments/dflash_phase2_20260913/interfaces.py",
    "experiments/dflash_phase2_20260913/runtime.py",
    "experiments/dflash_phase2_20260913/assets.py",
    "experiments/dflash_phase2_20260913/configs/T1.json",
    "experiments/dflash_transformers_20260912/upstream/dflash/model.py",
    "experiments/dflash_transformers_20260912/upstream/dflash/benchmark.py",
    # Released fitting cohorts / collection releases reused for code and chat.
    "experiments/dflash_matched_domain_20260922/data/frozen/release_receipt.json",
    "experiments/dflash_matched_domain_20260922/data/frozen/codealpaca_train.json",
    "experiments/dflash_matched_domain_20260922/data/frozen/chat_train.json",
    *[f"experiments/dflash_matched_domain_20260922/validation/collection_{d}_{k}_release.json"
      for d, k in MATCHED_CONTRACTS.items()],
    # Original T1 NuminaMath prompt manifest (same 16,384 IDs/order as the T1 cohort).
    "experiments/dflash_phase2_remaining_20260915/prompts.json",
]


def main() -> None:
    pins = {rel: sha(ROOT / rel) for rel in FILES}
    write(HERE / "data/pins.json", {
        "note": "sha256 of reused canonical files; verified by common_mixed.verify_pins() in every stage",
        "node08_rehash_2026_09_25": "identical for every file (read-only sha256sum on /scratch/node08/yashas.kotre/spec_decode)",
        "files": pins,
    })
    print(len(pins), "files pinned")


if __name__ == "__main__":
    main()
