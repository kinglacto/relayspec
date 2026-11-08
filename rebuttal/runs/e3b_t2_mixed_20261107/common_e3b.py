"""E3b (T2 = Qwen3-4B target <- Qwen3-8B DFlash drafter, one mixed-domain fit): shared constants, the pre-registered
evaluation cells, source pins, policy gates, release checks and the shared extraction-lock helpers.

Launches nothing. Import has no side effects (the code-bundle import check imports e3b_eval.py, which imports this module).
Every digest/sha helper is byte-for-byte the formula of the reused paper code
(experiments/paper_expansion_20260919/common.py: digest = sha256(json.dumps(v, sort_keys=True))).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REL = "rebuttal/runs/e3b_t2_mixed_20261107"
CODE_PREFIX = "e3b_t2_mixed_20261107"                              # keys this package adds to a contract's `code` field

EXPANSION = ROOT / "experiments/paper_expansion_20260919"          # canonical capture / fit / evaluator (unchanged)
T2T4 = ROOT / "experiments/dflash_matched_domain_t2_t4_20260923"   # the paper's T2/T4 collection package (unchanged)
MATCHED = ROOT / "experiments/dflash_matched_domain_20260922"      # frozen CodeAlpaca/Chat fitting pools (selection seed 20260922)
PHASE2 = ROOT / "experiments/dflash_phase2_20260913"               # pair configs, workloads, interfaces, runtime facade
T1MIX = ROOT / "experiments/mixed_fit_t1_20260925"                 # the paper's T1 mixed fit (Table 5): selection + matcher
T1SB = ROOT / "experiments/specbench_t1_20260925"                  # the paper's T1 Spec-Bench package (Table 5)
E3 = ROOT / "rebuttal/runs/e3_t4_mixed_20261107"                   # T4 mixed fit: the same 16,384 (+48 reserve) rows
E2A = ROOT / "rebuttal/runs/e2a_fresh_transfer_20261106"           # frozen fresh cohorts
E2B = ROOT / "rebuttal/runs/e2b_t2_refit_20261107"                 # T2 CodeAlpaca refit (paper T2 contract reconstruction)
STAGING_HASHES = ROOT / "rebuttal/runs/node_stage_20261106/expected_model_hashes.json"

PAIR = "T2"
DOMAINS = ("math", "codealpaca", "chat")
COUNTS = {"math": 5462, "codealpaca": 5461, "chat": 5461}          # identical to the T1 mixed fit and E3
RESERVE = 16                                                       # = E3's 16 next-ranked clean rows per domain
TOTAL = 16_384
SELECTION_SALT = "20260925-mixed"                                  # identical to the T1 mixed fit and E3
SUBSET_SEED = "mixed_20261107"
RUN_ID = f"{PAIR}_subset{SUBSET_SEED}_fivew"                       # fit_cross run id
TARGET_WIDTH, SOURCE_WIDTH = 5 * 2560, 5 * 4096                    # Qwen3-4B target / Qwen3-8B source five-layer slices
MAP_SHAPE = (5, 4096, 2560)                                        # Interface(fusion 4096x20480, target width 2560)
FOLDED_SHAPE = (4096, 12800)
MAP_PARAMETERS = 5 * 4096 * 2560                                   # 52,428,800 (same count as T1/T4)
EXPORT_REL = f"{REL}/fits/{RUN_ID}/export/overrides.safetensors"
MANIFEST_REL = f"{REL}/manifests/{PAIR}_mixed_20261107.json"
QWEN_TOKENIZER = "model_staging/dflash_qwen3_4b/target"            # configs/T2.json target_model (= tokenizer)
QWEN_TOKENIZER_SHA256 = {                                          # = expected_model_hashes.json; identical for Qwen3-8B
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
}
PAPER_VERSIONS = {"torch": "2.13.0+cu129", "transformers": "5.16.1", "vllm": "0.28.0+cu129", "peft": "0.20.0",
                  "safetensors": "0.8.0"}
LOGS = Path(os.environ.get("E3B_LOGS", "/home/yashas.kotre/spec_decode/rebuttal/logs/e3b"))
LOCK = Path(os.environ.get("E3B_EXTRACT_LOCK", str(ROOT / ".rebuttal-extract.lock")))

STAGES = (
    "collection_preflight_authorized",   # A0 node check + A1 bounded generation/capture
    "generation_authorized",             # A2 full generation (+ eligibility audit)
    "capture_authorized",                # A3 full capture of the released final selection (+ full audit)
    "fit_preflight_authorized",          # B1 manifest + 2-update fit
    "fit_authorized",                    # B2 manifest + 6,144-update fit
    "evaluation_preflight_authorized",   # C1 bounded evaluation preflights
    "evaluation_authorized",             # C2 full evaluation
)

# ---------------------------------------------------------------- pre-registered evaluation cells (README section 2.5)
CANONICAL_WARMUP = "experiments/dflash_phase2_20260913/data/workloads/qwen/warmup.json"
WORKLOAD = "experiments/dflash_phase2_20260913/data/workloads/qwen/{task}_confirmation.json"
SPECBENCH_SHARDS = [f"experiments/specbench_t1_20260925/data/shards/specbench_t1_shard{k}.json" for k in range(4)]
SPECBENCH_COHORT = "experiments/specbench_t1_20260925/data/specbench_t1_cohort.json"   # local only (aggregation)
SPECBENCH_PREFLIGHT_SHARD = 0
MAPPED_PASSES, NATIVE_PASSES, AR_PASSES = [0, 1, 2], [0, 1, 2], [0]


def _fresh(cohort, task):
    return dict(cell=f"fresh_{cohort}", kind="fresh", tier="core" if cohort in ("math", "gsm", "chat") else "code",
                task=task, eval_files=[f"{REL}/fresh/qwen/{cohort}_fresh.json"], fresh_cohort=cohort,
                arms={"mapped": MAPPED_PASSES, "native": NATIVE_PASSES})


def _original(task):
    return dict(cell=f"original_{task}", kind="original", tier="original_numina" if task in ("math", "gsm") else "original", task=task,
                eval_files=[WORKLOAD.format(task=task)], fresh_cohort=None,
                arms={"mapped": MAPPED_PASSES, "native": NATIVE_PASSES})


CELLS = [
    dict(cell="specbench", kind="specbench", tier="core", task="chat", eval_files=SPECBENCH_SHARDS, fresh_cohort=None,
         arms={"ar": AR_PASSES, "native": NATIVE_PASSES, "mapped": MAPPED_PASSES}),
    _fresh("math", "math"), _fresh("gsm", "gsm"), _fresh("chat", "chat"),
    _fresh("code", "code"), _fresh("codealpaca", "code"),        # --task is the canonical parser's placeholder here
    _original("math"), _original("gsm"), _original("code"), _original("chat"),
]
TIERS = ("core", "code", "original", "original_numina")   # default render: core,code,original (README 2.5, 5)
CELL = {c["cell"]: c for c in CELLS}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, compact: bool = False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(value, separators=(",", ":"), ensure_ascii=False) if compact else \
        json.dumps(value, indent=1, ensure_ascii=False)
    tmp.write_text(text + "\n")
    tmp.replace(path)


def sha(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value) -> str:
    """Identical to experiments/paper_expansion_20260919/common.py:digest (contract keys, feature/rollout stems)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def stem(record_id: str) -> str:
    return digest(record_id)


def rank(domain: str, record_id: str) -> str:
    """Identical to experiments/mixed_fit_t1_20260925/common_mixed.py:rank and E3 common_e3.rank (same salt)."""
    return hashlib.sha256(f"{SELECTION_SALT}:{domain}:{record_id}".encode()).hexdigest()


# ---------------------------------------------------------------- pins and the shared extraction lock
def pin_mismatches() -> dict:
    pins = read(HERE / "data/pins.json")["node"]
    return {rel: (want, sha(ROOT / rel) if (ROOT / rel).is_file() else None)
            for rel, want in pins.items() if not (ROOT / rel).is_file() or sha(ROOT / rel) != want}


def lock_shared(retries: int = 5, wait: int = 10) -> int:
    """Take the SHARED extraction lock (flock(2) on .rebuttal-extract.lock, which every job's `flock ... tar -xf` takes
    exclusively) and verify data/pins.json while holding it; retried because a concurrent re-extraction briefly removes
    files. Returns the open descriptor (unlock() or process exit releases it). E3B_LOCK_RETRY_WAIT: local tests only."""
    wait = int(os.environ.get("E3B_LOCK_RETRY_WAIT", wait))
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


def unlock(fd) -> None:
    if fd is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def verify_pins() -> dict:
    """Refuse to run if any reused canonical file or frozen data file needed on the node changed since packaging
    (checked under the shared extraction lock, with retries)."""
    unlock(lock_shared())
    return read(HERE / "data/pins.json")["node"]


# ---------------------------------------------------------------- gates
def policy() -> dict:
    return read(HERE / "execution_policy.json")


def guard(stage: str) -> None:
    assert stage in STAGES, stage
    if not policy().get(stage, False):
        raise RuntimeError(f"{stage} is false in {REL}/execution_policy.json; stage not released")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("This stage requires a recorded Slurm allocation")


def require_release(path: Path, **expect) -> dict:
    """Manual release receipt written locally by release.py after a passed machine audit and a human review."""
    if not Path(path).is_file():
        raise RuntimeError(f"Missing release receipt {path}")
    value = read(path)
    if not (value.get("passed") and value.get("manual_audit") and value.get("unresolved_disagreements", 0) == 0):
        raise RuntimeError(f"Release {path} is not a passed manual release")
    for key, want in expect.items():
        if value.get(key) != want:
            raise RuntimeError(f"Release {path}: {key}={value.get(key)!r}, expected {want!r}")
    return value


# ---------------------------------------------------------------- frozen training rows (stage A)
def selection() -> dict:
    receipt = read(HERE / "data/selection_receipt.json")
    path = HERE / "data/selection.json"
    if sha(path) != receipt["selection_sha256"]:
        raise RuntimeError("data/selection.json changed after the selection receipt")
    value = read(path)
    for domain in DOMAINS:
        rows = value["domains"][domain]["rows"]
        if [r["role"] for r in rows] != ["selected"] * COUNTS[domain] + ["reserve"] * RESERVE:
            raise RuntimeError(f"Selection layout changed for {domain}")
    return value


def frozen_rows(domain: str) -> list[dict]:
    """Replacement for run_pair_collection.released_rows(): the E3b rows of one domain (N selected + 16 reserve, rank
    order) in the matched-domain frozen schema (prompt_token_ids_by_family['qwen']). Requires the manual selection
    release (validation/selection_release.json)."""
    receipt_path = HERE / "data/frozen/release_receipt.json"
    receipt = read(receipt_path)
    require_release(HERE / "validation/selection_release.json", frozen_receipt_sha256=sha(receipt_path))
    if not (receipt.get("training_ready") and receipt.get("decontamination_passed")
            and receipt.get("unresolved_disagreements") == 0):
        raise RuntimeError("E3b frozen selection has not passed its decontamination gate")
    path = HERE / f"data/frozen/{domain}_train.json"
    if sha(path) != receipt["artifact_sha256_before_release_receipt"][path.name]:
        raise RuntimeError(f"Frozen E3b {domain} manifest changed after release")
    rows = read(path)["rows"]
    expected = COUNTS[domain] + RESERVE
    if len(rows) != expected or len({row["id"] for row in rows}) != expected:
        raise RuntimeError(f"Expected {expected} unique E3b {domain} rows")
    return rows


def final_selection(ordered_ids: list[str], ineligible: set[str], n: int) -> list[str]:
    """Pre-registered rule (README 2.3): the first n eligible rows in rank order among the n selected + 16 reserve."""
    kept = [i for i in ordered_ids if i not in ineligible][:n]
    if len(kept) != n:
        raise RuntimeError("Reserve rows exhausted: fewer than n eligible rollouts (stop rule)")
    return kept


def collection_release(domain: str) -> dict:
    """The single manual release of run_pair_collection for this domain (its own full-generation/capture gate)."""
    paths = sorted((HERE / "validation").glob(f"pair_collection_{PAIR}_{domain}_*_release.json"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one collection release for {domain}, found {len(paths)}")
    value = read(paths[0])
    if not (value.get("passed") and value.get("manual_audit") and value.get("unresolved_disagreements") == 0):
        raise RuntimeError(f"Unreleased collection {paths[0]}")
    return value


def collection_folder(domain: str) -> Path:
    return HERE / "pair_collection" / PAIR / domain / collection_release(domain)["contract"]


def final_ids(domain: str) -> list[str]:
    release = require_release(HERE / "validation/eligibility_release.json")
    ids = release["final_selection_ids"][domain]
    if len(ids) != COUNTS[domain] or len(set(ids)) != COUNTS[domain] or digest(ids) != release["final_selection_sha256"][domain]:
        raise RuntimeError(f"{domain}: final selection in the eligibility release is inconsistent")
    order = [r["id"] for r in frozen_rows(domain)]
    if [i for i in order if i in set(ids)] != ids:
        raise RuntimeError(f"{domain}: final selection is not in rank order")
    return ids


def export_release() -> dict:
    return require_release(HERE / "validation/export_release.json", export_path=EXPORT_REL)


def node_report(name: str, value: dict) -> Path:
    """Machine audits are written on the node under node_reports/ (never shipped in the bundle, so a re-extraction can
    never overwrite them) and copied to the shared log directory for local review."""
    out = HERE / "node_reports" / name
    write(out, value)
    LOGS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, LOGS / f"{out.stem}_{os.environ.get('SLURM_JOB_ID', 'nojob')}.json")
    return out


def canonical_case(method: str, eval_file: str | None = None, fresh_cohort: str | None = None) -> dict:
    """The canonical T2 case of experiments/paper_expansion_20260919/evaluate.py:resolve_case (configs/T2.json), with
    'eval' swapped where the cell registers a different file (+ E2a's fresh_cohort marker)."""
    c = read(PHASE2 / "configs/T2.json")
    case = dict(target=c["target_model"], adapter=None, tokenizer=c["target_model"],
                draft=c["native_draft"] if method == "native" else c["source_draft"], source_model=c["source_model"],
                layers=c["native_layers"] if method == "native" else c["target_layers"],
                eval=eval_file, warmup=c["warmup"], pair=PAIR)
    if fresh_cohort:
        case["fresh_cohort"] = fresh_cohort
    return case
