#!/usr/bin/env python3
"""Record sha256 pins of every reused canonical file (CPU, local; launches nothing) -> data/pins.json.

"node": files imported/read UNCHANGED on the compute node; common_e3.verify_pins() re-hashes them before
        every stage, so a stale or edited code bundle fails closed. All of them must be in the code bundle
        (see README "Code bundle": three TREES entries must be added to build_code_bundle.py).
"local_only": files used only by the local CPU selection step (not shipped to the node).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402

NODE = [
    # Canonical T4 collection, alignment memo, matched evaluator (experiments/dflash_matched_domain_t2_t4_20260923).
    "experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py",
    "experiments/dflash_matched_domain_t2_t4_20260923/t4_alignment_cache.py",
    "experiments/dflash_matched_domain_t2_t4_20260923/build_t4_alignment_cache.py",
    "experiments/dflash_matched_domain_t2_t4_20260923/capture_t4_cached.py",
    "experiments/dflash_matched_domain_t2_t4_20260923/audit_t4_alignment_cache.py",
    "experiments/dflash_matched_domain_t2_t4_20260923/diagnose_t4_eligibility.py",
    "experiments/dflash_matched_domain_t2_t4_20260923/audit_preflight.py",
    "experiments/dflash_matched_domain_t2_t4_20260923/build_fit_manifest.py",
    "experiments/dflash_matched_domain_t2_t4_20260923/fit_matched.py",
    "experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py",
    # Canonical capture, fitter, data loader, evaluator (experiments/paper_expansion_20260919).
    "experiments/paper_expansion_20260919/collect_missing.py",
    "experiments/paper_expansion_20260919/fit_cross.py",
    "experiments/paper_expansion_20260919/cross_data.py",
    "experiments/paper_expansion_20260919/common.py",
    "experiments/paper_expansion_20260919/evaluate.py",
    # Position sampling (quarter nested in historical half), historical digest, interfaces, runtime facade.
    "experiments/dflash_mse25_20260914/sampling.py",
    "experiments/dflash_mse50_20260914/sampling.py",
    "experiments/dflash_phase2_20260913/common.py",
    "experiments/dflash_phase2_20260913/interfaces.py",
    "experiments/dflash_phase2_20260913/runtime.py",
    "experiments/dflash_phase2_20260913/assets.py",
    "experiments/dflash_phase2_20260913/configs/T4.json",
    "experiments/dflash_phase2_20260913/t4/generation.py",
    "experiments/dflash_phase2_20260913/t4/upstream/experiments/handoff_transfer/cross/alignment.py",
    "experiments/dflash_transformers_20260912/upstream/dflash/model.py",
    "experiments/dflash_transformers_20260912/upstream/dflash/benchmark.py",
    # Original evaluation prompts (Tables 3/4) and warmups.
    *[f"experiments/dflash_phase2_20260913/data/workloads/llama/{t}_confirmation.json" for t in ("math", "gsm", "code", "chat")],
    "experiments/dflash_phase2_20260913/data/workloads/llama/math_warmup.json",
    # Byte-identical package copies of the original matched prompts (read by the matched harness via BASE).
    *[f"{e3.REL}/matched/data/frozen/{d}_{s}.json" for d in ("codealpaca", "chat") for s in ("confirmation", "warmup")],
]

LOCAL_ONLY = [
    "experiments/mixed_fit_t1_20260925/prepare_cohort.py",
    "experiments/mixed_fit_t1_20260925/common_mixed.py",
    "experiments/mixed_fit_t1_20260925/data/selection.json",
    "experiments/mixed_fit_t1_20260925/data/sources/T1_cohort.json",
    "experiments/dflash_phase2_remaining_20260915/prompts.json",
    "experiments/dflash_phase2_remaining_20260915/rollout_vllm/runner.py",
    "experiments/dflash_phase2_remaining_20260915/rollout_vllm/reuse_llama.py",
    *[f"experiments/dflash_matched_domain_20260922/data/frozen/{d}_{s}.json"
      for d in ("codealpaca", "chat") for s in ("confirmation", "warmup")],
    "experiments/dflash_matched_domain_20260922/data/frozen/codealpaca_train.json",
    "experiments/dflash_matched_domain_20260922/data/frozen/chat_train.json",
    "experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/run_seed_extension.py",
    "experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/evaluate_matched.py",
    "experiments/specbench_t1_20260925/specbench_eval.py",
    "experiments/specbench_t1_20260925/data/specbench_question.jsonl",
    "rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval_matched.py",
    "rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval.py",
    "rebuttal/runs/node_stage_20261106/build_code_bundle.py",
    "ICLR_v2/audit/expansion_data.json",
    "ICLR_v2/audit/sources/p1_summary.json",
    "ICLR_v2/generated/samedomain_rows.tex",
    "ICLR_v2/generated/crossdomain_rows.tex",
]


def main() -> None:
    node = {rel: e3.sha(e3.ROOT / rel) for rel in NODE}
    local = {rel: e3.sha(e3.ROOT / rel) for rel in LOCAL_ONLY}
    for name, want in e3.MATCHED_COPY_SHA256.items():
        if node[f"{e3.REL}/matched/data/frozen/{name}"] != want or \
                local[f"experiments/dflash_matched_domain_20260922/data/frozen/{name}"] != want:
            raise SystemExit(f"matched copy {name} differs from the original paper file")
    if node["experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py"] != e3.MATCHED_HARNESS_SHA256:
        raise SystemExit("Local matched harness differs from the paper's recorded code_sha256")
    e3.write(HERE / "data/pins.json", {
        "note": "sha256 of reused canonical files. 'node' is re-verified by common_e3.verify_pins() in every stage.",
        "node": node,
        "local_only": local,
    })
    print(len(node), "node pins,", len(local), "local-only pins")


if __name__ == "__main__":
    main()
