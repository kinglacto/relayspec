#!/usr/bin/env python3
"""Informational overlap of the Spec-Bench T4 cohort with prompts used elsewhere in the repository (CPU only).

The 480 T4 records carry exactly the T1 package's question texts (build_cohort.py asserts it; only the target-family
token IDs differ), so the T1 package's text-level overlap report (experiments/specbench_t1_20260925/overlap_check.py:
template-group and normalized exact-prompt matches against the repository-wide exposure index of 2026-09-25, which
includes the training/fit inputs of the T4 single-domain fits used here) applies unchanged. It is copied with its sha256.
For the E3 mixed fit, E3's own decontamination (data/decontamination_report.json) checked the full Spec-Bench file
against all 49,152 pool rows at id/exact/normalized/Qwen-token/Llama-token/substring-containment level.
Spec-Bench is a fixed public benchmark: nothing is excluded. Writes data/overlap_check.json.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_sb as sb  # noqa: E402


def main():
    t4 = sb.read(HERE / "data/specbench_t4_cohort.json")
    t1 = sb.read(sb.T1SB / "data/specbench_t1_cohort.json")
    same_text = sum(a["id"] == b["id"] and a["messages"] == b["messages"] and a["category"] == b["category"]
                    for a, b in zip(t4, t1))
    assert same_text == len(t4) == len(t1) == 480
    t1_overlap_path = sb.T1SB / "data/overlap_check.json"
    t1_overlap = sb.read(t1_overlap_path)
    e3_path = sb.E3 / "data/decontamination_report.json"
    e3 = sb.read(e3_path)
    specbench_in_e3_scope = [k for k, v in e3["eval_cohorts"].items()
                             if v["path"] == "experiments/specbench_t1_20260925/data/specbench_question.jsonl"]
    assert specbench_in_e3_scope and sb.sha(sb.T1SB / "data/specbench_question.jsonl") == sb.SRC_SHA
    out = dict(
        note="informational only; Spec-Bench is used in full",
        texts_identical_to_t1_cohort=same_text,
        t1_text_level_overlap=dict(source=str(t1_overlap_path.relative_to(sb.ROOT)), sha256=sb.sha(t1_overlap_path),
                                   per_category=t1_overlap["per_category"], total_any=t1_overlap["total_any"],
                                   training_like_files=t1_overlap["training_like_files"],
                                   files_containing_overlaps=sorted(t1_overlap["files_containing_overlaps"])),
        e3_mixed_fit_decontamination=dict(source=str(e3_path.relative_to(sb.ROOT)), sha256=sb.sha(e3_path),
                                          specbench_cohort_keys=specbench_in_e3_scope, levels=e3["levels"],
                                          pool_hits=e3["pool_hits"], selected_hits=e3["selected_hits"], passed=e3["passed"]),
        reading="272/480 questions (all mt_bench, qa, summarization; 32 math_reasoning) occur in repository benchmark/eval "
                "files (upstream EAGLE benchmark data, Sept-14 paired-AR eval manifests, GSM8K eval cohorts, serving/LoRA eval "
                "requests); none occurs in any training, fit, rollout or capture file, and E3's mixed pools have zero hits.")
    sb.write(HERE / "data/overlap_check.json", out)
    print("texts identical to T1:", same_text, "| T1 overlap any:", t1_overlap["total_any"],
          "| training-like files:", t1_overlap["training_like_files"], "| E3 selected hits:", e3["selected_hits"])


if __name__ == "__main__":
    main()
