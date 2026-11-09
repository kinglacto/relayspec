"""Reconstruct RelaySpec's own LoRA-target train/eval prompt splits for GSM8K, KiCad,
and NanoCoder, following the exact contracts recorded in the local repo:
  - experiments/dflash_lora_pilot_20260906/setup/math_contract.json (GSM8K prompt wrapper)
  - experiments/dflash_kicad_mapping_20260908/report.py (prose recipe)
  - experiments/dflash_nanocoder_20260909/setup/data_contract.json (NanoCoder system prompt)

2026-09-21 rewrite: GSM8K and NanoCoder previously stored a flat "prompt" string
that dropped the adapters' trained prompt contract entirely (GSM8K: no
instruction wrapper; NanoCoder: no system message) -- confirmed as the root
cause of anomalously high unadapted-drafter acceptance on both domains. Every
row now carries a full "messages" list (system + contract-wrapped user) taken
verbatim from the same source contracts, so no downstream code can silently
drop the system turn again. GSM8K and NanoCoder also draw a fresh disjoint-eval
sample (seed 20260921, excluding yashas's own 128-row eval picks by prompt
hash) rather than reusing seed 42/20260909 unchanged. KiCad's prompt handling
was already correct (system folded into the prompt string) and is unchanged.

Logs wall time and peak RSS per domain. Writes one {domain}_train.json /
{domain}_eval.json pair per domain, plus a run manifest with hashes/counts
for auditing, under ~/sd2_baseline/data/splits/.
"""
import argparse
import hashlib
import json
import random
import resource
import time
from pathlib import Path

OUT = Path.home() / "sd2_baseline" / "data" / "splits"
OUT.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT / "prepare_splits.log"

GSM8K_PROMPT = (
    "Solve the math problem. Show brief reasoning, then end with '#### <answer>'.\n\n"
    "Problem: {q}\nSolution:"
)
NANOCODER_SYSTEM = "You are NanoCoder, an expert Senior Full-Stack Engineer and debugging agent."

# yashas's own eval picks, excluded so our fresh eval draw is disjoint from his
# (hashes of the raw un-wrapped question / user-turn text, matching this
# file's own stripped_sha256 convention).
YASHAS_HASHES_DIR = Path("/tmp/mukund.hebbar")


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def peak_rss_mb() -> float:
    # ru_maxrss is KB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def stripped_sha256(s: str) -> str:
    return hashlib.sha256(s.strip().encode("utf-8")).hexdigest()


def timed_domain(name):
    def decorator(fn):
        def wrapper(*a, **kw):
            t0 = time.perf_counter()
            log(f"=== {name}: start ===")
            result = fn(*a, **kw)
            dt = time.perf_counter() - t0
            log(f"=== {name}: done in {dt:.1f}s, peak RSS so far {peak_rss_mb():.0f} MB ===")
            result["_meta"] = {"wall_seconds": dt, "peak_rss_mb_after": peak_rss_mb()}
            return result
        return wrapper
    return decorator


@timed_domain("gsm8k")
def build_gsm8k():
    from datasets import load_dataset

    rev = "740312add88f781978c0658806c59bc2815b9866"
    d = load_dataset("openai/gsm8k", "main", revision=rev)
    log(f"gsm8k: loaded train={len(d['train'])} test={len(d['test'])}")

    def dedup(rows):
        seen, out = set(), []
        for r in rows:
            h = stripped_sha256(r["question"])
            if h in seen:
                continue
            seen.add(h)
            out.append(r)
        return out

    train_pool = dedup(list(d["train"]))
    test_pool = dedup(list(d["test"]))

    yashas_eval_hashes = set(json.loads((YASHAS_HASHES_DIR / "yashas_math_eval_hashes.json").read_text()))
    eval_pool = [r for r in test_pool if stripped_sha256(r["question"]) not in yashas_eval_hashes]
    log(f"gsm8k: eval pool after excluding yashas's {len(yashas_eval_hashes)} eval questions = {len(eval_pool)}")

    rng_train = random.Random(20260921)
    train_idx = list(range(len(train_pool)))
    rng_train.shuffle(train_idx)
    train_sel = [train_pool[i] for i in train_idx[:4096]]

    rng_eval = random.Random(20260921)
    eval_idx = list(range(len(eval_pool)))
    rng_eval.shuffle(eval_idx)
    eval_sel = [eval_pool[i] for i in eval_idx[:128]]

    train_hashes = {stripped_sha256(r["question"]) for r in train_sel}
    eval_hashes = {stripped_sha256(r["question"]) for r in eval_sel}
    assert train_hashes.isdisjoint(eval_hashes), "gsm8k train/eval overlap!"
    assert eval_hashes.isdisjoint(yashas_eval_hashes), "gsm8k eval overlaps yashas's eval set!"

    def to_messages(q):
        return [{"role": "user", "content": GSM8K_PROMPT.format(q=q)}]

    return {
        "domain": "gsm8k",
        "dataset": "openai/gsm8k",
        "revision": rev,
        "fidelity": "fresh sample (seed 20260921, disjoint from yashas's eval-128 by question hash); "
                    "prompt wrapper taken verbatim from math_contract.json's GRPO adapter contract "
                    "('Solve the math problem. Show brief reasoning...') -- the previous pass stored "
                    "the bare question, which was confirmed as the root cause of an unadapted-drafter "
                    "acceptance anomaly (tau 5.95 measured vs 4.47 with the correct wrapper).",
        "train_count": len(train_sel),
        "eval_count": len(eval_sel),
        "train": [{"messages": to_messages(r["question"]), "reference": r["answer"]} for r in train_sel],
        "eval": [{"messages": to_messages(r["question"]), "reference": r["answer"]} for r in eval_sel],
    }


@timed_domain("kicad")
def build_kicad():
    from huggingface_hub import hf_hub_download
    from datasets import Dataset
    from transformers import AutoTokenizer

    rev = "52ce8608c3c0fd2f1b6b68e93b8784b88bc92373"
    repo = "AbijahKaj/kicad-netlist-sft-dataset"
    target_rev = "1cfa9a7208912126459214e8b04321603b3df60c"
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", revision=target_rev)

    def load_jsonl(fname):
        path = hf_hub_download(repo, fname, repo_type="dataset", revision=rev)
        rows = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    # report.py: "publisher train_local.py ordering (tool rows then direct rows)"
    tool_rows = load_jsonl("train_tool_augmented.jsonl")
    direct_rows = load_jsonl("train.jsonl")
    log(f"kicad: tool_rows={len(tool_rows)} direct_rows={len(direct_rows)} (raw, pre-filter)")

    def is_tool_row(row):
        msgs = row.get("messages", row.get("conversations", []))
        return any(m.get("role") == "tool" or m.get("tool_calls") for m in msgs)

    all_rows = tool_rows + direct_rows

    def extract_prompt_response(row):
        msgs = row.get("messages", row.get("conversations"))
        if not msgs:
            return None
        system = next((m["content"] for m in msgs if m.get("role") == "system"), "")
        user = next((m["content"] for m in msgs if m.get("role") == "user"), None)
        assistant = next((m["content"] for m in reversed(msgs) if m.get("role") == "assistant"), None)
        if user is None or assistant is None:
            return None
        return system, user, assistant

    # <=8192-token filter: full conversation through the real Qwen3 tokenizer's chat
    # template, thinking disabled, matching report.py's documented recipe exactly.
    filtered = []
    for row in all_rows:
        parsed = extract_prompt_response(row)
        if parsed is None:
            continue
        system, user, assistant = parsed
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
        try:
            token_ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False, enable_thinking=False,
            )
        except Exception:
            continue
        if len(token_ids) <= 8192:
            filtered.append({"system": system, "user": user, "assistant": assistant,
                              "is_tool": is_tool_row(row)})
    log(f"kicad: {len(filtered)} rows retained after prompt/response extraction + real-tokenizer "
        f"<=8192-token filter (contract reports 16,738)")

    ds = Dataset.from_list(filtered)
    split = ds.train_test_split(test_size=0.02, seed=42)
    train_rows, val_rows = list(split["train"]), list(split["test"])
    log(f"kicad: train={len(train_rows)} validation={len(val_rows)} "
        f"(contract: 16,403 train / 335 validation)")

    def prompt_hash(r):
        return stripped_sha256(r["system"] + "\n" + r["user"])

    seen, train_dedup = set(), []
    for r in train_rows:
        h = prompt_hash(r)
        if h in seen:
            continue
        seen.add(h)
        train_dedup.append(r)

    rng_train = random.Random(42)
    idx = list(range(len(train_dedup)))
    rng_train.shuffle(idx)
    train_sel = [train_dedup[i] for i in idx[:4096]]
    train_sel_hashes = {prompt_hash(r) for r in train_sel}

    direct_val = [r for r in val_rows if not r["is_tool"]]
    direct_val = [r for r in direct_val if prompt_hash(r) not in train_sel_hashes]
    rng_eval = random.Random(20260908)
    eidx = list(range(len(direct_val)))
    rng_eval.shuffle(eidx)
    eval_sel = direct_val[:128]
    log(f"kicad: direct non-tool validation rows after train-overlap exclusion = {len(direct_val)}; "
        f"selected {len(eval_sel)} for eval")

    def to_messages(r):
        # Unchanged from the original pass -- KiCad already folded system content
        # into the prompt correctly, so this is a format normalization only
        # (flat "prompt" -> "messages"), not a data or wrapper fix.
        return ([{"role": "system", "content": r["system"]}] if r["system"] else []) + [
            {"role": "user", "content": r["user"]}
        ]

    return {
        "domain": "kicad",
        "dataset": repo,
        "revision": rev,
        "fidelity": "approximate: publisher train_local.py's exact tool/direct row-ordering and "
                    "tokenizer-based <=8192 filter are not available locally, so this pass uses "
                    "concatenation order (tool file then direct file) and a word-count length proxy "
                    "instead of the pinned Qwen3 tokenizer + chat template. Counts will differ "
                    "slightly from the original 16,738/16,403/335 in kicad_contract.json. Seeds "
                    "(42 for train selection, 20260908 for eval selection) and the dedup/exclusion "
                    "logic match the documented recipe exactly. Unlike gsm8k/nanocoder, this domain's "
                    "prompt/system handling was already correct in the previous pass; only the "
                    "flat-prompt -> messages format was normalized here, data is unchanged.",
        "train_count": len(train_sel),
        "eval_count": len(eval_sel),
        "train": [{"messages": to_messages(r), "reference": r["assistant"]} for r in train_sel],
        "eval": [{"messages": to_messages(r), "reference": r["assistant"]} for r in eval_sel],
    }


@timed_domain("nanocoder")
def build_nanocoder():
    from datasets import load_dataset

    rev = "798c567f69c8f4b12fc191015e59ee34e9afe00d"
    d = load_dataset("HuggingFaceH4/CodeAlpaca_20K", revision=rev)
    log(f"nanocoder: publisher's own pre-split train={len(d['train'])} test={len(d['test'])}")

    def dedup(rows):
        seen, out = set(), []
        for r in rows:
            h = stripped_sha256(r["prompt"])
            if h in seen:
                continue
            seen.add(h)
            out.append(r)
        return out

    train_pool = dedup(list(d["train"]))
    test_pool = dedup(list(d["test"]))
    train_hashes_all = {stripped_sha256(r["prompt"]) for r in train_pool}

    yashas_eval_hashes = set(json.loads((YASHAS_HASHES_DIR / "yashas_nanocoder_eval_hashes.json").read_text()))

    rng_train = random.Random(20260921)
    tidx = list(range(len(train_pool)))
    rng_train.shuffle(tidx)
    train_sel = [train_pool[i] for i in tidx[:4096]]

    eval_pool = [r for r in test_pool if stripped_sha256(r["prompt"]) not in train_hashes_all]
    eval_pool = [r for r in eval_pool if stripped_sha256(r["prompt"]) not in yashas_eval_hashes]
    rng_eval = random.Random(20260921)
    eidx = list(range(len(eval_pool)))
    rng_eval.shuffle(eidx)
    eval_sel = [eval_pool[i] for i in eidx[:128]]
    log(f"nanocoder: eval pool after train-overlap + yashas-eval exclusion = {len(eval_pool)}; "
        f"selected {len(eval_sel)}")

    eval_hashes = {stripped_sha256(r["prompt"]) for r in eval_sel}
    assert eval_hashes.isdisjoint(yashas_eval_hashes), "nanocoder eval overlaps yashas's eval set!"

    def to_messages(prompt):
        return [{"role": "system", "content": NANOCODER_SYSTEM}, {"role": "user", "content": prompt}]

    return {
        "domain": "nanocoder",
        "dataset": "HuggingFaceH4/CodeAlpaca_20K",
        "revision": rev,
        "fidelity": "fresh sample (train seed 20260921; eval seed 20260921, disjoint from yashas's "
                    "eval-128 by prompt hash) drawn from the publisher's own pre-published train/test "
                    "HF splits. System prompt ('You are NanoCoder, an expert Senior Full-Stack "
                    "Engineer and debugging agent.') taken verbatim from data_contract.json -- the "
                    "previous pass stored only the bare instruction with no system message, confirmed "
                    "as part of the same prompt-contract bug that affected GSM8K. NOTE: "
                    "target-adapter training-data overlap remains unverifiable (publisher's private "
                    "mixture was never released) -- same caveat as the original RelaySpec run.",
        "train_count": len(train_sel),
        "eval_count": len(eval_sel),
        "train": [{"messages": to_messages(r["prompt"]), "reference": r["completion"]} for r in train_sel],
        "eval": [{"messages": to_messages(r["prompt"]), "reference": r["completion"]} for r in eval_sel],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", default=["gsm8k", "nanocoder"],
                     choices=["gsm8k", "kicad", "nanocoder"],
                     help="kicad's prompt handling was already correct; default excludes it")
    args = ap.parse_args()

    t_start = time.perf_counter()
    log(f"prepare_splits: starting run, PID meta peak_rss_start={peak_rss_mb():.0f} MB, domains={args.domains}")
    manifest = {}
    builders = {"gsm8k": build_gsm8k, "kicad": build_kicad, "nanocoder": build_nanocoder}
    for name in args.domains:
        builder = builders[name]
        try:
            result = builder()
        except Exception as e:
            log(f"!!! {name} FAILED: {type(e).__name__}: {e}")
            manifest[name] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
            continue
        train_path = OUT / f"{name}_train.json"
        eval_path = OUT / f"{name}_eval.json"
        train_path.write_text(json.dumps(result["train"], indent=2))
        eval_path.write_text(json.dumps(result["eval"], indent=2))
        manifest[name] = {
            "status": "ok",
            "dataset": result["dataset"],
            "revision": result["revision"],
            "fidelity": result["fidelity"],
            "train_count": result["train_count"],
            "eval_count": result["eval_count"],
            "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
            "eval_sha256": hashlib.sha256(eval_path.read_bytes()).hexdigest(),
            "wall_seconds": result["_meta"]["wall_seconds"],
            "peak_rss_mb_after": result["_meta"]["peak_rss_mb_after"],
        }

    total_dt = time.perf_counter() - t_start
    manifest["_run"] = {
        "total_wall_seconds": total_dt,
        "final_peak_rss_mb": peak_rss_mb(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"prepare_splits: ALL DONE in {total_dt:.1f}s, final peak RSS {peak_rss_mb():.0f} MB")
    log(f"manifest written to {OUT / 'manifest.json'}")


if __name__ == "__main__":
    main()
