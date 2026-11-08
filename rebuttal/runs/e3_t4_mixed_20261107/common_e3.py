"""E3 (T4 mixed-domain fit): shared constants, source pins and stage gates. Launches nothing.

Every GPU/CPU entry point of this package imports this module. It refuses to run when a reused canonical
file no longer matches data/pins.json ("node" section), when the stage flag in execution_policy.json is
false, or outside a Slurm allocation. Import has no side effects (the code-bundle import check imports the
evaluation wrappers, which import this module).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REL = "rebuttal/runs/e3_t4_mixed_20261107"

EXPANSION = ROOT / "experiments/paper_expansion_20260919"      # canonical capture/fit/evaluator
T2T4 = ROOT / "experiments/dflash_matched_domain_t2_t4_20260923"  # canonical T4 collection + matched harness
MATCHED = ROOT / "experiments/dflash_matched_domain_20260922"     # frozen CodeAlpaca/Chat cohorts
PHASE2 = ROOT / "experiments/dflash_phase2_20260913"              # pair configs, workloads, T4 bridge/alignment
T1MIX = ROOT / "experiments/mixed_fit_t1_20260925"                 # selection/decontamination template

PAIR = "T4"
DOMAINS = ("math", "codealpaca", "chat")
COUNTS = {"math": 5462, "codealpaca": 5461, "chat": 5461}         # identical to the T1 mixed fit
RESERVE = 16                                                       # next-ranked clean rows per domain (pre-registered)
TOTAL = 16_384
SELECTION_SALT = "20260925-mixed"                                  # identical to the T1 mixed fit
SUBSET_SEED = "mixed_20261107"
RUN_ID = f"{PAIR}_subset{SUBSET_SEED}_fivew"                       # fit_cross run id
# Llama-3.1 system-header date, per domain, exactly as each paper T4 single-domain fit rendered its prompts:
#   NuminaMath fits (original runner.py, E2 collect_missing.py): no date_string -> template default "26 Jul 2024"
#   CodeAlpaca/Chat fits (run_pair_collection.py LLAMA_DATE):    "22 Sep 2026"
LLAMA_DATE = {"math": "26 Jul 2024", "codealpaca": "22 Sep 2026", "chat": "22 Sep 2026"}
TARGET_WIDTH, SOURCE_WIDTH = 5 * 4096, 5 * 2560                    # Llama-3.1-8B / Qwen3-4B five-layer slices
MAP_SHAPE = (5, 2560, 4096)
FOLDED_SHAPE = (2560, 20480)
MAP_PARAMETERS = 5 * 2560 * 4096
EXPORT_REL = f"{REL}/fits/{RUN_ID}/export/overrides.safetensors"
MATCHED_HARNESS = T2T4 / "evaluate_matched.py"
# Byte-identical copies of the paper's matched confirmation/warmup prompts (E2a precedent), read by the matched harness
# through BASE = HERE/"matched" so the node needs no extra code-bundle data tree. sha256 = the originals' = the values
# recorded as eval_sha256/warmup_sha256 in the paper's T4 matched contracts.
MATCHED_COPY = HERE / "matched"
MATCHED_COPY_SHA256 = {
    "codealpaca_confirmation.json": "b296114c12bea6b7360632caaf5f6a635b9c7bb68677bdfdcf9d08e12c70fe80",
    "codealpaca_warmup.json": "3d59b5f10e02797cddf204720864f113b5314ea9224279cf5403ed309b61bc3e",
    "chat_confirmation.json": "cd06fc1f1b219ec26e8b7cb4ee6af0fdd81b2ad152c314f1f1bc05f19066f6e3",
    "chat_warmup.json": "241a34209676b8f478fd35355104768896533e57515eef86918c74b17197adff",
}
MATCHED_HARNESS_SHA256 = "b9c7e39c65db3456e2ba527e2e5008e73d21141db992cc9a95cfbc2fb4dc326f"  # = code_sha256 in the paper's T4 matched contracts
# Shared home: audit copies for local review. E3_LOGS overrides it only for the local CPU tests (tests/cpu_smoke.py).
LOGS = Path(os.environ.get("E3_LOGS", "/home/yashas.kotre/spec_decode/rebuttal/logs/e3"))

STAGES = (
    "collection_preflight_authorized",
    "generation_authorized",
    "alignment_preflight_authorized",
    "alignment_authorized",
    "capture_authorized",
    "fit_preflight_authorized",
    "fit_authorized",
    "evaluation_preflight_authorized",
    "evaluation_authorized",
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


def digest(value) -> str:
    """Identical to experiments/paper_expansion_20260919/common.py:digest (contract keys, file stems)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def stem(record_id: str) -> str:
    return digest(record_id)


def rank(domain: str, record_id: str) -> str:
    """Identical to experiments/mixed_fit_t1_20260925/common_mixed.py:rank (same salt)."""
    return hashlib.sha256(f"{SELECTION_SALT}:{domain}:{record_id}".encode()).hexdigest()


def verify_pins() -> dict:
    """Refuse to run if any reused canonical file needed on the node changed since packaging."""
    pins = read(HERE / "data/pins.json")["node"]
    for name, want in MATCHED_COPY_SHA256.items():
        if pins.get(f"{REL}/matched/data/frozen/{name}") != want:
            raise RuntimeError(f"pins.json does not pin the matched copy {name}")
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


def require_release(path: Path, **expect) -> dict:
    """Manual release receipt written locally by release.py after a passed machine audit."""
    if not path.is_file():
        raise RuntimeError(f"Missing release receipt {path}")
    value = read(path)
    if not (value.get("passed") and value.get("manual_audit") and value.get("unresolved_disagreements", 0) == 0):
        raise RuntimeError(f"Release {path} is not a passed manual release")
    for key, want in expect.items():
        if value.get(key) != want:
            raise RuntimeError(f"Release {path}: {key}={value.get(key)!r}, expected {want!r}")
    return value


def selection() -> dict:
    """Frozen selection; its sha256 is pinned in data/selection_receipt.json and the manual selection release."""
    receipt = read(HERE / "data/selection_receipt.json")
    path = HERE / "data/selection.json"
    if sha(path) != receipt["selection_sha256"]:
        raise RuntimeError("data/selection.json changed after the decontamination receipt")
    value = read(path)
    for domain in DOMAINS:
        rows = value["domains"][domain]["rows"]
        if len(rows) != COUNTS[domain] + RESERVE or [r["role"] for r in rows] != ["selected"] * COUNTS[domain] + ["reserve"] * RESERVE:
            raise RuntimeError(f"Selection layout changed for {domain}")
    return value


def frozen_rows(domain: str) -> list[dict]:
    """Replacement for run_pair_collection.released_rows(): the E3 rows (N selected + RESERVE) of one domain,
    in rank order, in the matched-domain frozen schema. Requires the manual selection release."""
    receipt_path = HERE / "data/frozen/release_receipt.json"
    receipt = read(receipt_path)
    require_release(HERE / "validation/selection_release.json", frozen_receipt_sha256=sha(receipt_path))
    if not (receipt.get("training_ready") and receipt.get("decontamination_passed")
            and receipt.get("unresolved_disagreements") == 0):
        raise RuntimeError("E3 frozen selection has not passed its decontamination gate")
    path = HERE / f"data/frozen/{domain}_train.json"
    if sha(path) != receipt["artifact_sha256_before_release_receipt"][path.name]:
        raise RuntimeError(f"Frozen E3 {domain} manifest changed after release")
    rows = read(path)["rows"]
    expected = COUNTS[domain] + RESERVE
    if len(rows) != expected or len({row["id"] for row in rows}) != expected:
        raise RuntimeError(f"Expected {expected} unique E3 {domain} rows")
    return rows


def collection_release(domain: str) -> dict:
    """The single manual full-collection release of run_pair_collection for this domain (its own gate)."""
    paths = sorted((HERE / "validation").glob(f"pair_collection_{PAIR}_{domain}_*_release.json"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one collection release for {domain}, found {len(paths)}")
    value = read(paths[0])
    if not (value.get("passed") and value.get("manual_audit") and value.get("unresolved_disagreements") == 0):
        raise RuntimeError(f"Unreleased collection {paths[0]}")
    return value


def collection_folder(domain: str) -> Path:
    return HERE / "pair_collection" / PAIR / domain / collection_release(domain)["contract"]


def alignment_full_release(domain: str) -> dict:
    return require_release(HERE / f"validation/{PAIR}_{domain}_alignment_full_release.json")


def final_ids(domain: str) -> list[str]:
    """Pre-registered final rows: the first COUNTS[domain] alignment-eligible rows in rank order."""
    release = alignment_full_release(domain)
    ids = release["final_selection_ids"]
    if len(ids) != COUNTS[domain] or len(set(ids)) != COUNTS[domain] or digest(ids) != release["final_selection_sha256"]:
        raise RuntimeError(f"{domain}: final selection in the alignment release is inconsistent")
    order = [r["id"] for r in frozen_rows(domain)]
    if [i for i in order if i in set(ids)] != ids:
        raise RuntimeError(f"{domain}: final selection is not in rank order")
    return ids


def node_report(name: str, value: dict) -> Path:
    """Machine audits are written on the node under node_reports/ (never shipped in the code bundle, so a
    re-extracted bundle can never overwrite them) and copied to the shared log directory for local review."""
    out = HERE / "node_reports" / name
    write(out, value)
    LOGS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, LOGS / f"{out.stem}_{os.environ.get('SLURM_JOB_ID', 'nojob')}.json")
    return out
