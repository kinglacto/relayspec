#!/usr/bin/env python3
"""Write data/pins.json: sha256 of every reused canonical file the T4 Spec-Bench evaluation reads on the node, plus this
stage's frozen data files (CPU, local; run after build_cohort.py). common_sb.lock_shared() and node_check.py refuse to
run when any of them differs on the node (checked under the shared extraction lock, with retries).

Canonical values are asserted against the hashes recorded in the paper's T4 canonical contracts (evaluate.py,
common.py, upstream dflash/model.py, t4/generation.py, workloads/llama/math_warmup.json) and E3's data/pins.json.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_sb as sb  # noqa: E402

CANONICAL = [
    "experiments/paper_expansion_20260919/evaluate.py",
    "experiments/paper_expansion_20260919/common.py",
    "experiments/paper_expansion_20260919/bridge_profile.py",
    "experiments/dflash_transformers_20260912/upstream/dflash/__init__.py",
    "experiments/dflash_transformers_20260912/upstream/dflash/model.py",
    "experiments/dflash_transformers_20260912/upstream/dflash/benchmark.py",
    "experiments/dflash_phase2_20260913/common.py",
    "experiments/dflash_phase2_20260913/runtime.py",
    "experiments/dflash_phase2_20260913/assets.py",
    "experiments/dflash_phase2_20260913/interfaces.py",
    "experiments/dflash_phase2_20260913/configs/T4.json",
    "experiments/dflash_phase2_20260913/data/workloads/llama/math_warmup.json",
    "experiments/dflash_phase2_20260913/t4/generation.py",
    "experiments/dflash_phase2_20260913/t4/paths.py",
    "experiments/dflash_phase2_20260913/t4/upstream/experiments/handoff_transfer/cross/bridge.py",
]
RECORDED = {  # values in the paper's T4 canonical contracts / E3 pins
    "experiments/paper_expansion_20260919/evaluate.py": sb.EVALUATE_SHA,
    "experiments/paper_expansion_20260919/common.py": sb.COMMON_SHA,
    "experiments/dflash_transformers_20260912/upstream/dflash/model.py": sb.UPSTREAM_SHA,
    "experiments/dflash_phase2_20260913/t4/generation.py": sb.BRIDGE_SHA,
    "experiments/dflash_phase2_20260913/data/workloads/llama/math_warmup.json": sb.WARMUP_SHA,
    "experiments/dflash_phase2_20260913/configs/T4.json": "b590bea58a9a282e4c3584918c7f6d26537d50a82eaa2acd3c4e03f48ee84509",
}


def main():
    sel = sb.read(HERE / "cohort_selection.json")
    data = [f"{sb.REL}/cohort_selection.json", sel["cohort"], *sel["shards"]]
    node = {rel: sb.sha(sb.ROOT / rel) for rel in CANONICAL + data}
    for rel, want in RECORDED.items():
        assert node[rel] == want, (rel, node[rel], want)
    e3_pins = sb.read(sb.E3 / "data/pins.json")["node"]
    for rel, value in node.items():
        if rel in e3_pins:
            assert e3_pins[rel] == value, f"{rel} differs from E3's pin"
    sb.write(sb.HERE / "data/pins.json", dict(
        note="sha256 of the canonical files read by the T4 Spec-Bench evaluation on the node and of this stage's frozen "
             "data; verified on the node under the shared extraction lock (common_sb.lock_shared, node_check.py).",
        node=node))
    print(len(node), "pins written")


if __name__ == "__main__":
    main()
