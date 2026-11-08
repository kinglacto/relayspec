#!/usr/bin/env python3
"""CPU-only tokenization check: re-render every frozen Spec-Bench T4 prompt under the NODE runtime (Slurm job, no GPU).
Transposition of experiments/specbench_t1_20260925/check_tokenization.py to the Llama-3.1 rendering.

The frozen prompt_token_ids were rendered locally (transformers 5.3.0 / tokenizers 0.22.2); the node venv has newer
versions. The canonical evaluator consumes the stored IDs, so a difference would not change what is decoded, but it
would mean the node runtime renders the Llama template differently. This job re-renders (1) all 480 cohort prompts,
(2) every row of the four shard files and (3) the 13 canonical T4 workload files (workloads/llama/*, 1,056 rows) on the
staged node tokenizer (model_staging/phase2_llama/llama8-source) with
  builder  : apply_chat_template(tokenize=False, add_generation_prompt=True, date_string=<pinned date>) -> encode(add_special_tokens=False)
  tokenized: apply_chat_template(tokenize=True, add_generation_prompt=True, date_string=<pinned date>)
and records, for information, that the evaluator's fallback (no date_string; used only if a row had no stored IDs,
which never happens) differs from the stored IDs only in the template-default date line. audit_preflights.py requires
zero builder/tokenized mismatches on files whose sha256 equal the local ones.

  node : check_tokenization.py            (gated by evaluation_preflight_authorized + Slurm; writes tokcheck/node_render.json)
  local: check_tokenization.py --local    (local tokenizer copy; writes validation_local/tokcheck_local.json)
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_sb as sb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    a = ap.parse_args()
    if not a.local:
        sb.guard("evaluation_preflight_authorized")
    from transformers import AutoTokenizer
    tdir = sb.LLAMA_TOKENIZER_LOCAL if a.local else sb.LLAMA_TOKENIZER_NODE
    tok = AutoTokenizer.from_pretrained(str(tdir), local_files_only=True)
    sel = sb.read(HERE / "cohort_selection.json")
    date = sel["llama_date"]
    assert date == sb.LLAMA_DATE

    def builder(text):
        s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                    date_string=date)
        return tok.encode(s, add_special_tokens=False)

    def tokenized(messages):
        out = tok.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True, date_string=date)
        return list(out["input_ids"] if isinstance(out, dict) else out)

    def fallback_date_only(messages, ids):
        s = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tok.encode(s.replace("Today Date: 26 Jul 2024", f"Today Date: {date}"), add_special_tokens=False) == ids

    files = {"cohort": sel["cohort"], **{f"shard{i}": p for i, p in enumerate(sel["shards"])}}
    for n in sb.HIST_LLAMA_FILES:
        files[f"historical_{n}"] = str((sb.HIST_LLAMA / f"{n}.json").relative_to(sb.ROOT))
    report = dict(job_id=os.environ.get("SLURM_JOB_ID"), host=os.uname().nodename, mode="local" if a.local else "node",
                  versions={k: importlib.metadata.version(k) for k in ["transformers", "tokenizers", "torch"]},
                  tokenizer_dir=str(tdir), tokenizer_sha256={n: hashlib.sha256((tdir / n).read_bytes()).hexdigest()
                                                             for n in sb.LLAMA_TOKENIZER_SHA256},
                  llama_date=date, files={})
    report["tokenizer_files_match_pinned_revision"] = report["tokenizer_sha256"] == sb.LLAMA_TOKENIZER_SHA256
    total_bad = 0
    for name, rel in files.items():
        rows = sb.read(sb.ROOT / rel)
        bad_b = [r["id"] for r in rows if builder(r["messages"][0]["content"]) != r["prompt_token_ids"]]
        bad_t = [r["id"] for r in rows if tokenized(r["messages"]) != r["prompt_token_ids"]]
        fb = sum(fallback_date_only(r["messages"], r["prompt_token_ids"]) for r in rows)
        report["files"][name] = dict(path=rel, sha256=sb.sha(sb.ROOT / rel), rows=len(rows), builder_mismatch=bad_b,
                                     tokenized_mismatch=bad_t, info_fallback_differs_only_in_date=fb)
        total_bad += len(bad_b) + len(bad_t)
    report["total_mismatches"] = total_bad
    report["passed"] = total_bad == 0 and report["tokenizer_files_match_pinned_revision"]
    out = HERE / ("validation_local/tokcheck_local.json" if a.local else "tokcheck/node_render.json")
    sb.write(out, report)
    print("TOKCHECK", "PASS" if report["passed"] else "FAIL", total_bad, report["versions"], out)


if __name__ == "__main__":
    main()
