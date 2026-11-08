"""E3 Spec-Bench stage (T4 = Llama-3.1-8B-Instruct target <- Qwen3-4B DFlash drafter): shared constants, arm
registry, pins, policy gates and the extraction-lock helpers. Launches nothing; no side effects on import.

Transposition of experiments/specbench_t1_20260925 (the paper's Table 5 package) from --pair T1 to --pair T4.
Everything that is not a T4 asset, the Llama prompt rendering or a checkpoint identity is copied from that package.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
E3 = HERE.parent
E3_REL = "rebuttal/runs/e3_t4_mixed_20261107"
REL = f"{E3_REL}/specbench"
CODE_PREFIX = "e3_t4_mixed_20261107/specbench"      # keys added to the contract's `code` field

EXPANSION = ROOT / "experiments/paper_expansion_20260919"   # canonical evaluator (unchanged)
PHASE2 = ROOT / "experiments/dflash_phase2_20260913"        # pair configs, workloads, T4 bridge
T1SB = ROOT / "experiments/specbench_t1_20260925"           # the paper's T1 Spec-Bench package (design source)

PAIR = "T4"
TASK_PLACEHOLDER = "chat"   # the canonical parser requires --task; the case/contract carry no task once eval is swapped

# ---- cohort (identical to the T1 package except the target-family rendering) ----
SRC = HERE / "data/specbench_question.jsonl"
SRC_SHA = "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04"
SRC_URL = "https://raw.githubusercontent.com/hemingkx/Spec-Bench/main/data/spec_bench/question.jsonl"
MT_BENCH = {"writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"}
GROUPS = ["mt_bench", "translation", "summarization", "qa", "math_reasoning", "rag"]
SEED = 20260925                 # T1 rule: advance from here until the shard-0 preflight covers all six groups
T1_SHARD_SEED = 20260926        # what the T1 package used (attempt 1)
SHARDS, PER_GROUP, PADS = 4, 20, 8
PAD_SOURCE = {"translation": 4, "qa": 4}            # per shard, from the next shard
PF_INDEX = [0, 18, 36, 54, 72, 90, 108, 127]        # canonical evaluate.py --preflight selection
PF_CAPS = [1, 16, 64, 64, 64, 64, 64, 2048]
CAP = 2048
MAX_CONTEXT_T4 = 8192           # configs/T4.json:max_context
HIST_PROMPT_RULE = 3056         # historical workload rule (prompt <= 3,056 tokens under both families)
LLAMA_MAX_POSITIONS = 131072    # llama8-source/config.json max_position_embeddings
DRAFT_MAX_POSITIONS = 40960     # dflash_qwen3_4b/draft/config.json max_position_embeddings
# The canonical T4 workloads (configs/T4.json eval/warmup) carry this fixed Llama-3.1 system-header date; derived and
# asserted from experiments/dflash_phase2_20260913/data/workloads/llama/math_confirmation.json (as E2a's builder).
LLAMA_DATE = "11 Sep 2026"
HIST_LLAMA = PHASE2 / "data/workloads/llama"
HIST_LLAMA_FILES = ["chat_confirmation", "chat_development", "chat_warmup", "code_confirmation", "code_development",
                    "code_warmup", "gsm_confirmation", "gsm_development", "gsm_warmup", "math_confirmation",
                    "math_development", "math_warmup", "warmup"]
# Llama-3.1-8B-Instruct tokenizer, revision 4699cc75 (= rebuttal/runs/node_stage_20261106/expected_model_hashes.json
# phase2_llama/llama8-source/*; the staged node files carry these hashes).
LLAMA_TOKENIZER_SHA256 = {
    "chat_template.jinja": "e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65",
    "tokenizer.json": "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b",
    "tokenizer_config.json": "671ecdff1a4241f7d3e0ad21d347ada7d90f673810906727c124972e3ce03465",
    "special_tokens_map.json": "94e708c3f5e64acf85bbe5ad01467a1248faadb73e83b41793087ecced586e8f",
    "config.json": "ad98082c6bc4ea7078915219241814762be259de16d6ca5f170ba02820b3928b",
}
LLAMA_TOKENIZER_LOCAL = E3 / "sources/llama_tokenizer"   # local byte copy (E3 package, not shipped)
LLAMA_TOKENIZER_NODE = ROOT / "model_staging/phase2_llama/llama8-source"
E2A_TOKENIZER_LOCAL = ROOT / "rebuttal/runs/e2a_fresh_transfer_20261106/sources/llama_tokenizer"  # same revision, no .jinja

# ---- canonical T4 contract pins (values recorded in the paper's T4 canonical contracts) ----
PAPER_VERSIONS = {"torch": "2.13.0+cu129", "transformers": "5.16.1", "peft": "0.20.0", "safetensors": "0.8.0"}
EVALUATE_SHA = "ddc05c57591967afa4ae5e38a8746997a2e0c4305cdf4bf59464b717630c5c0f"
COMMON_SHA = "65187d9d9a3777ed43e17f92b115c3e461e0a79e1781f205b3a58ccdf42aca20"
UPSTREAM_SHA = "f55b7fe0a4c0b3073e0f9cdce547cce29f4b8e2168c4d2818760007c43b7651e"
BRIDGE_SHA = "1d636fa9b0d992c3c10e57e56d2c683cb4266e439263b9c311d47653e911b366"
WARMUP_SHA = "668f0c198cc56a7e2f0ab5515a3e867098b53a41353ab60ab78b24473c4adb73"   # workloads/llama/math_warmup.json
TARGET_CONFIG_SHA = "ad98082c6bc4ea7078915219241814762be259de16d6ca5f170ba02820b3928b"
DRAFT_CONFIG_SHA = {"native": "a995f9265c9627628e3205eec41273451c968c18b50af1735a2ec73d3e5b3fa2",   # llama8-draft
                    "source": "2de97cdf48f429628074d229d024753f1ea02b575732983d6ed2bc882bbd63c8"}   # dflash_qwen3_4b/draft

# ---- arms (pre-registered in README.md) ----
BACKUP = "/home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments"
# Paths and sha256 = rebuttal/runs/e2a_fresh_transfer_20261106/make_jobs.py:ckpt() and checkpoint_sha256.txt (read-only
# sha256sum on Turing, 2026-11-06); the same sha256 are recorded as checkpoint_sha(256) in the paper's T4 contracts.
REFERENCE_FITS = {
    "mapped_numina_subset43": ("numina_fits",
                               f"{BACKUP}/paper_expansion_20260919/fits/T4_subset43_fivew/export/overrides.safetensors",
                               "8226c4b6d73881cc5cd24cab342c26e3882f5ae151f0b249a016783231190cdc"),
    "mapped_numina_subset44": ("numina_fits",
                               f"{BACKUP}/paper_expansion_20260919/fits/T4_subset44_fivew/export/overrides.safetensors",
                               "9feeb8afddd74f6dfb4adb0a093c685e0e0f4603ea1f3d74be75a7bacfbdb9d6"),
    "mapped_chat_s20260922": ("chat_fits",
                              f"{BACKUP}/dflash_matched_domain_t2_t4_20260923/fits/T4_subsetmatched_chat_20260922_fivew/export/overrides.safetensors",
                              "b63a65b34e304e57f4f71837f7d152fc3cc870a5f123230e9c4599803389feb6"),
    "mapped_chat_s20260923": ("chat_fits",
                              f"{BACKUP}/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_chat_20260923_fivew/export/overrides.safetensors",
                              "aae3b91c63540be1aa7d782fe61f42ae360eafc464256a4ef9b15e36d616e29e"),
    "mapped_chat_s20260924": ("chat_fits",
                              f"{BACKUP}/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_chat_20260924_fivew/export/overrides.safetensors",
                              "6b3f79e3b949a9d9e8a17a1ce79f5d2cab6f69c238d1cfea8ba884d84cb10935"),
}
# E3's fit export (= common_e3.EXPORT_REL); its sha256 is bound from E3's validation/export_release.json.
MIXED_CHECKPOINT = f"{E3_REL}/fits/T4_subsetmixed_20261107_fivew/export/overrides.safetensors"
E3_EXPORT_RELEASE = E3 / "validation/export_release.json"
PASSES = {"ar": [0], "native": [0, 1, 2], "mixed": [0, 1, 2], "reference": [0]}

FLAGS = ("evaluation_preflight_authorized", "evaluation_authorized", "mixed_arm_authorized")
LOCK = Path(os.environ.get("SB_EXTRACT_LOCK", str(ROOT / ".rebuttal-extract.lock")))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, indent=1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=indent, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value) -> str:
    """Identical to experiments/paper_expansion_20260919/common.py:digest (contract keys)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def group(category: str) -> str:
    return "mt_bench" if category in MT_BENCH else category


def preflight_rows(rows):
    """Identical to evaluate.py --preflight: sorted by len(json.dumps(row)), fixed indices."""
    ordered = sorted(rows, key=lambda r: len(json.dumps(r)))
    return [ordered[i] for i in PF_INDEX]


def base_arms() -> list[dict]:
    arms = [dict(arm="ar", family="ar", method="ar", checkpoint=None, checkpoint_sha256=None, passes=PASSES["ar"]),
            dict(arm="native", family="native", method="native", checkpoint=None, checkpoint_sha256=None,
                 passes=PASSES["native"])]
    for name, (family, path, digest_) in REFERENCE_FITS.items():
        arms.append(dict(arm=name, family=family, method="mapped", checkpoint=path, checkpoint_sha256=digest_,
                         passes=PASSES["reference"]))
    return arms


def mixed_arm(sha256: str) -> dict:
    assert len(sha256) == 64 and all(c in "0123456789abcdef" for c in sha256), sha256
    return dict(arm="mapped_mixed", family="mixed", method="mapped", checkpoint=MIXED_CHECKPOINT,
                checkpoint_sha256=sha256, passes=PASSES["mixed"])


def e3_export_release() -> dict:
    """E3's own manual export release (written by E3's release.py --stage export). Required to bind mapped_mixed."""
    if not E3_EXPORT_RELEASE.is_file():
        raise RuntimeError(f"E3 export release {E3_EXPORT_RELEASE} does not exist yet; mapped_mixed cannot be bound")
    value = read(E3_EXPORT_RELEASE)
    if not (value.get("passed") and value.get("manual_audit") and value.get("unresolved_disagreements", 0) == 0):
        raise RuntimeError("E3 export release is not a passed manual release")
    if value.get("export_path") != MIXED_CHECKPOINT:
        raise RuntimeError(f"E3 export path {value.get('export_path')} != {MIXED_CHECKPOINT}")
    return value


def policy() -> dict:
    return read(HERE / "execution_policy.json")


def guard(flag: str, mixed: bool = False) -> None:
    assert flag in FLAGS[:2], flag
    p = policy()
    if not p.get(flag, False):
        raise RuntimeError(f"{flag} is false in {REL}/execution_policy.json; stage not released")
    if mixed and not p.get("mixed_arm_authorized", False):
        raise RuntimeError(f"mixed_arm_authorized is false in {REL}/execution_policy.json; mapped_mixed not released")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("GPU/node work requires a recorded Slurm allocation")


def pin_mismatches() -> dict:
    pins = read(HERE / "data/pins.json")["node"]
    return {rel: (want, sha(ROOT / rel) if (ROOT / rel).is_file() else None)
            for rel, want in pins.items() if not (ROOT / rel).is_file() or sha(ROOT / rel) != want}


def lock_shared(retries: int = 5, wait: int = 10) -> int:
    """Take the shared extraction lock (flock(2), the same lock `flock .rebuttal-extract.lock tar -xf` takes
    exclusively) and verify the pins while holding it; retried because a concurrent re-extraction briefly removes
    files. Returns the open descriptor (released by unlock() or at process exit). SB_LOCK_RETRY_WAIT overrides the
    back-off base (local CPU tests only)."""
    wait = int(os.environ.get("SB_LOCK_RETRY_WAIT", wait))
    for attempt in range(retries):
        fd = os.open(LOCK, os.O_RDONLY)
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


def unlock(fd: int | None) -> None:
    if fd is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
