"""Shared constants, source pins and stage gates for the mixed-domain T1 fit.

Nothing here launches work. Every GPU/CPU entry point in this package imports
this module first; it refuses to run when a reused canonical source file no
longer matches the sha256 recorded in data/pins.json, when the stage flag in
execution_policy.json is false, or outside a Slurm allocation.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REL = "experiments/mixed_fit_t1_20260925"
EXPANSION = ROOT / "experiments/paper_expansion_20260919"
MATCHED = ROOT / "experiments/dflash_matched_domain_20260922"

PAIR = "T1"
DOMAINS = ("math", "codealpaca", "chat")
COUNTS = {"math": 5462, "codealpaca": 5461, "chat": 5461}
TOTAL = 16_384
SELECTION_SALT = "20260925-mixed"
SUBSET_SEED = "mixed_20260925"                      # -> fit run id T1_subsetmixed_20260925_fivew
RUN_ID = f"{PAIR}_subset{SUBSET_SEED}_fivew"
TARGET_WIDTH, SOURCE_WIDTH = 20_480, 12_800         # five 4096 / 2560 hidden-state slices
MAP_PARAMETERS = 5 * 2560 * 4096                    # five rectangular Xavier maps

# Released matched-domain T1 collections whose paired features are reused as-is.
MATCHED_CONTRACTS = {
    "codealpaca": "ea3d84edd8751b79185ba241d4aa2b3558f0b3b594e1f8ccfc0756136e635557",
    "chat": "ba89d45b88f8e0a89079c4b232a6d9c5c003a5e2890d01416267fd08cb626c5f",
}
# Canonical T1 NuminaMath cohort (the 16,384 trajectories behind T1_mse25_n16384_e3_lr0.001).
MATH_COHORT = Path("/home/yashas.kotre/spec_decode/phase2_shared_audit/T1/cohort.json")
MATH_COHORT_SHA256 = "11f0feab807d0cc333ac1f82e759f6cf12f242edad8d1904a4c36ae94b5cdae6"

# Stage keys in execution_policy.json.
STAGES = (
    "capture_preflight_authorized",
    "capture_authorized",
    "fit_preflight_authorized",
    "fit_authorized",
    "export_validation_authorized",
)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stem(record_id: str) -> str:
    """Feature/rollout file stem used by every matched-domain collection."""
    return hashlib.sha256(json.dumps(record_id, sort_keys=True).encode()).hexdigest()


def rank(domain: str, record_id: str) -> str:
    return hashlib.sha256(f"{SELECTION_SALT}:{domain}:{record_id}".encode()).hexdigest()


def verify_pins() -> dict:
    """Refuse to run if any reused canonical source changed since packaging."""
    pins = read(HERE / "data/pins.json")["files"]
    bad = {rel: (want, sha(ROOT / rel) if (ROOT / rel).is_file() else None)
           for rel, want in pins.items()
           if not (ROOT / rel).is_file() or sha(ROOT / rel) != want}
    if bad:
        raise RuntimeError(f"Reused canonical sources differ from data/pins.json: {bad}")
    return pins


def guard(stage: str) -> None:
    assert stage in STAGES, stage
    policy = read(HERE / "execution_policy.json")
    if not policy.get(stage, False):
        raise RuntimeError(f"{stage} is false in {REL}/execution_policy.json; stage not released")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("This stage requires a recorded Slurm allocation")


def require_release(name: str, contract: str) -> dict:
    """Per-stage manual release written by write_release.py after an audit passes."""
    path = HERE / "validation" / name
    if not path.is_file():
        raise RuntimeError(f"Missing release receipt {path}")
    release = read(path)
    if not (release.get("passed") and release.get("manual_audit") and release.get("contract") == contract):
        raise RuntimeError(f"Missing or stale audited release: {path}")
    return release


def selection() -> dict:
    """Frozen cohort selection; its sha256 is pinned in data/selection_receipt.json."""
    receipt = read(HERE / "data/selection_receipt.json")
    path = HERE / "data/selection.json"
    if sha(path) != receipt["selection_sha256"]:
        raise RuntimeError("data/selection.json changed after the decontamination receipt")
    value = read(path)
    for domain in DOMAINS:
        if len(value["domains"][domain]["rows"]) != COUNTS[domain]:
            raise RuntimeError(f"Selection count changed for {domain}")
    return value
