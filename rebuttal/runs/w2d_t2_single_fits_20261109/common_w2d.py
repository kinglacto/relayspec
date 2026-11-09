"""W2D (T2 = Qwen3-4B target <- Qwen3-8B DFlash drafter): two single-domain fits (NuminaMath, Chat) on the paper's full
16,384-prompt T2 fit cohorts, built by reusing E3b's already-collected rows and collecting only the missing rows with E3b's
(= the paper's T2) pipeline. Constants, gates, pins and the shared-lock helpers. Import has no side effects.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REL = "rebuttal/runs/w2d_t2_single_fits_20261109"
CODE_PREFIX = "w2d_t2_single_fits_20261109"

EXPANSION = ROOT / "experiments/paper_expansion_20260919"          # canonical capture / fit / evaluator (unchanged)
T2T4 = ROOT / "experiments/dflash_matched_domain_t2_t4_20260923"   # the paper's T2 collector (unchanged)
MATCHED = ROOT / "experiments/dflash_matched_domain_20260922"      # frozen Chat fitting pool (paper T2 Chat fits)
PHASE2 = ROOT / "experiments/dflash_phase2_20260913"
E3B = ROOT / "rebuttal/runs/e3b_t2_mixed_20261107"
E3B_REL = "rebuttal/runs/e3b_t2_mixed_20261107"

PAIR = "T2"
DOMAINS = ("math", "chat")
TOTAL = 16_384
E3B_COUNTS = {"math": 5462, "chat": 5461}                          # E3b final selections (eligibility release)
NEW_COUNTS = {"math": TOTAL - 5462, "chat": TOTAL - 5461}          # rows collected here
E3B_CONTRACTS = {"math": "9cf4620754bbbffe3a108d3405b2f45c3208a668e430e37f97d78723f810f81f",
                 "chat": "2db4f1feee386da42be6bafcb558bbe184fbe991e6166284a6c1d5272adc647b"}
E3B_NODE = "node09"
E3B_NODE_FEATURES = "/scratch/node09/yashas.kotre/spec_decode/rebuttal/runs/e3b_t2_mixed_20261107/pair_collection/T2/{domain}/{key}/features"
SUBSET_SEED = {"math": "w2dmath_20261109", "chat": "w2dchat_20261109"}
RUN_ID = {d: f"{PAIR}_subset{SUBSET_SEED[d]}_fivew" for d in DOMAINS}
EXPORT_REL = {d: f"{REL}/fits/{RUN_ID[d]}/export/overrides.safetensors" for d in DOMAINS}
MANIFEST_REL = {d: f"{REL}/manifests/{PAIR}_{d}_w2d_20261109.json" for d in DOMAINS}
SPECBENCH_SHARDS = [f"experiments/specbench_t1_20260925/data/shards/specbench_t1_shard{k}.json" for k in range(4)]
LOGS = Path(os.environ.get("W2D_LOGS", "/home/yashas.kotre/spec_decode/rebuttal/logs/w2d"))
LOCK = Path(os.environ.get("W2D_EXTRACT_LOCK", str(ROOT / ".rebuttal-extract.lock")))
STAGES = ("collection_preflight_authorized", "generation_authorized", "capture_authorized", "fit_preflight_authorized",
          "fit_authorized", "evaluation_preflight_authorized", "evaluation_authorized")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, compact: bool = False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(value, separators=(",", ":"), ensure_ascii=False) if compact else json.dumps(value, indent=1, ensure_ascii=False)
    tmp.write_text(text + "\n")
    tmp.replace(path)


def sha(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value) -> str:
    """= experiments/paper_expansion_20260919/common.py:digest."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def stem(record_id: str) -> str:
    return digest(record_id)


# ---------------------------------------------------------------- pins + shared extraction lock (E3b pattern)
def pin_mismatches() -> dict:
    pins = read(HERE / "data/pins.json")["node"]
    return {rel: (want, sha(ROOT / rel) if (ROOT / rel).is_file() else None)
            for rel, want in pins.items() if not (ROOT / rel).is_file() or sha(ROOT / rel) != want}


def unlock(fd) -> None:
    if fd is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def lock_shared(retries: int = 5, wait: int = 10) -> int:
    for attempt in range(retries):
        fd = os.open(LOCK, os.O_RDONLY | os.O_CREAT, 0o644)
        fcntl.flock(fd, fcntl.LOCK_SH)
        try:
            bad = pin_mismatches()
        except (OSError, ValueError, KeyError) as error:
            bad = {"error": repr(error)}
        if not bad:
            return fd
        unlock(fd)
        if attempt == retries - 1:
            raise RuntimeError(f"Pinned sources differ from data/pins.json: {bad}")
        time.sleep(wait * (attempt + 1))
    raise AssertionError("unreachable")


def verify_pins() -> None:
    unlock(lock_shared())


def guard(stage: str) -> None:
    assert stage in STAGES, stage
    if not read(HERE / "execution_policy.json").get(stage, False):
        raise RuntimeError(f"{stage} is false in {REL}/execution_policy.json")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("This stage requires a recorded Slurm allocation")


def require_release(path, **expect) -> dict:
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"Missing release receipt {path}")
    value = read(path)
    if not (value.get("passed") and value.get("manual_audit") and value.get("unresolved_disagreements", 0) == 0):
        raise RuntimeError(f"Release {path} is not a passed manual release")
    for key, want in expect.items():
        if value.get(key) != want:
            raise RuntimeError(f"Release {path}: {key}={value.get(key)!r}, expected {want!r}")
    return value


# ---------------------------------------------------------------- frozen rows collected here (the missing rows only)
def frozen_rows(domain: str) -> list[dict]:
    """Replacement for run_pair_collection.released_rows(): the rows of the paper's T2 <domain> fit cohort that E3b did not
    capture (pool order), in the matched-domain frozen schema (prompt_token_ids_by_family['qwen'])."""
    receipt = read(HERE / "data/frozen/release_receipt.json")
    if not (receipt.get("training_ready") and receipt.get("manual_audit_complete") and receipt.get("unresolved_disagreements") == 0):
        raise RuntimeError("W2D frozen rows have not passed their release gate")
    path = HERE / f"data/frozen/{domain}_train.json"
    if sha(path) != receipt["artifact_sha256_before_release_receipt"][path.name]:
        raise RuntimeError(f"Frozen W2D {domain} rows changed after release")
    rows = read(path)["rows"]
    if len(rows) != NEW_COUNTS[domain] or len({r["id"] for r in rows}) != NEW_COUNTS[domain]:
        raise RuntimeError(f"Expected {NEW_COUNTS[domain]} unique W2D {domain} rows")
    return rows


def collection_release(domain: str) -> dict:
    paths = sorted((HERE / "validation").glob(f"pair_collection_{PAIR}_{domain}_*_release.json"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one collection release for {domain}, found {len(paths)}")
    return require_release(paths[0])


def collection_folder(domain: str) -> Path:
    return HERE / "pair_collection" / PAIR / domain / collection_release(domain)["contract"]


def node_report(name: str, value: dict) -> Path:
    import shutil
    out = HERE / "node_reports" / name
    write(out, value)
    LOGS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, LOGS / f"{out.stem}_{os.environ.get('SLURM_JOB_ID', 'nojob')}.json")
    return out
