from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def resolve(path):
    value = str(path)
    for prefix in ["/tmp/yashas.kotre/spec_decode/", "/home/yashas.kotre/spec_decode/"]:
        if value.startswith(prefix):
            return ROOT / value[len(prefix):]
    candidate = Path(value)
    return candidate if candidate.is_absolute() else ROOT / candidate


def guard(stage, preflight):
    policy = read(HERE / "execution_policy.json")
    key = {
        ("solve", True): "preflight_authorized",
        ("solve", False): "full_solve_authorized",
        ("eval", True): "evaluation_preflight_authorized",
        ("eval", False): "evaluation_authorized",
    }[(stage, preflight)]
    if not policy.get(key, False):
        raise RuntimeError(f"{key} is false")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("GPU execution requires a recorded Slurm allocation")


def source_hashes():
    return {path.name: sha(path) for path in sorted(HERE.glob("*.py"))}


def run_id(pair, domain):
    return f"{pair}_matched_{domain}_weighted_feature_ls"

