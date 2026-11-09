"""Table 5 re-evaluation with the corrected stop rule (v2), for every method
on the LoRA-fine-tuned Qwen3-4B targets.

Why v2: eval_speedup.py stopped speculative decoding only at <|im_end|>
(151645), while its AR baseline (HF generate) and the main paper harness
(dflash.benchmark.stop_token_ids -> generation_config.eos_token_id) stop at
both <|im_end|> and <|endoftext|> (151643). On NanoCoder the speculative runs
therefore generated ~5% extra text after <|endoftext|>.

Guards so this cannot recur silently:
  * stops = target generation_config eos list, asserted == {151645, 151643};
    the same list is used for every method.
  * every prompt's generated token ids are hashed; each method is compared
    prompt-by-prompt with the unadapted drafter of the same task/seed (greedy
    speculative decoding is lossless), and mismatches are recorded + printed.
  * allocated CPUs, node, job id and stop ids are written into every result.

Protocol otherwise unchanged (eval_speedup.py machinery): BF16 Transformers,
SDPA, greedy, one serial request per GPU, 128 prompts, 2,048-token cap.
Results go to results_v2/{method}_{domain}_seed{seed}.json; nothing in
results/ is read or overwritten. AR is not re-run (HF generate already used
both stop ids); speedups over AR are computed at aggregation time.
"""
import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

import torch

ROOT = Path.home() / "sd2_baseline"
sys.path.insert(0, str(ROOT / "SpecForge"))
sys.path.insert(0, str(ROOT))

from eval_speedup import build_target, build_draft as build_draft_sd2, spec_generate_with_stats, log, EVAL_CAP  # noqa: E402
from eval_relayspec import build_draft as build_draft_relayspec  # noqa: E402
from eval_omnidraft import build_draft as build_draft_omnidraft, draft_latency  # noqa: E402

RESULTS = ROOT / "results_v2"
SCRATCH = Path("/tmp/mukund.hebbar")
EXPECTED_STOPS = {151645, 151643}


def checkpoint_paths(method, d, s):
    return {
        "relayspec": dict(maps_ckpt=ROOT / "modules_relayspec" / d / f"seed{s}" / "maps.pt"),
        "sd2_auf": dict(steering_ckpt=ROOT / "modules" / d / f"seed{s}" / "steering.pt"),
        "sd2_kl": dict(steering_ckpt=SCRATCH / "turing_home_archive/pruned_modules" / d / f"seed{s}_kl" / "steering.pt"),
        "sd2_full": dict(steering_ckpt=SCRATCH / "sd2_full_ckpts" / d / f"seed{s}_kl_full" / "steering.pt",
                         drafter_ckpt=SCRATCH / "sd2_full_ckpts" / d / f"seed{s}_kl_full" / "drafter.pt"),
        "omnidraft": dict(lora_ckpt=SCRATCH / "omnidraft_ckpts" / d / f"seed{s}" / "lora.pt"),
        "unadapted": {},
    }[method]


def build(method, d, s):
    ck = checkpoint_paths(method, d, s)
    for p in ck.values():
        assert Path(p).exists(), f"missing checkpoint {p}"
    if method == "unadapted":
        return build_draft_sd2(d), ck
    if method == "relayspec":
        return build_draft_relayspec(d, **ck), ck
    if method == "omnidraft":
        return build_draft_omnidraft(d, **ck), ck
    return build_draft_sd2(d, **ck), ck


def run(name, draft, target, rows, cap, stops):
    warm = torch.tensor([rows[0]["prompt_token_ids"]], device="cuda")
    spec_generate_with_stats(draft, target, warm, 32, stops, 0.0)
    per, out_rows = [], []
    tot_tok = tot_sec = tot_steps = 0
    for row in rows:
        ids = torch.tensor([row["prompt_token_ids"]], device="cuda")
        t0 = time.perf_counter()
        out, steps = spec_generate_with_stats(draft, target, ids, cap, stops, 0.0)
        dt = time.perf_counter() - t0
        gen = out[0, ids.shape[1]:].tolist()
        n = len(gen)
        tot_tok += n; tot_sec += dt; tot_steps += steps
        per.append(n / dt if dt > 0 else 0.0)
        out_rows.append({"group_id": row["group_id"], "tokens": n, "seconds": dt, "verification_steps": steps,
                         "last_token": gen[-1] if gen else None,
                         "sha1": hashlib.sha1(json.dumps(gen).encode()).hexdigest()})
    res = {"name": name, "tokens_per_second": sum(per) / len(per), "pooled_tokens_per_second": tot_tok / tot_sec,
           "tau": tot_tok / tot_steps, "total_tokens": tot_tok, "total_seconds": tot_sec,
           "total_verification_steps": tot_steps, "rows": out_rows}
    log(f"{name}: {len(rows)} prompts, {tot_tok} tokens, {tot_sec:.1f}s, mean_tps={res['tokens_per_second']:.2f}, tau={res['tau']:.3f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["unadapted", "relayspec", "sd2_auf", "sd2_kl", "sd2_full", "omnidraft"])
    ap.add_argument("--domain", required=True, choices=["gsm8k", "kicad", "nanocoder"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--draft-latency", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    out_path = RESULTS / f"{a.method}_{a.domain}_seed{a.seed}.json"
    assert not out_path.exists(), f"refusing to overwrite {out_path}"
    RESULTS.mkdir(exist_ok=True)

    target, tokenizer = build_target(a.domain)
    eos = target.generation_config.eos_token_id
    stops = [eos] if isinstance(eos, int) else list(eos)
    assert set(stops) == EXPECTED_STOPS, f"unexpected stop ids {stops}"
    rows = json.loads((ROOT / "data" / "responses" / f"{a.domain}_eval.json").read_text())
    if a.limit:
        rows = rows[:a.limit]
    cap = EVAL_CAP[a.domain]
    log(f"{a.method} {a.domain} seed{a.seed}: {len(rows)} prompts, cap={cap}, stops={stops}")

    draft, ck = build(a.method, a.domain, a.seed)
    res = run(f"{a.method}_{a.domain}_seed{a.seed}", draft, target, rows, cap, stops)
    result = {"method": a.method, "domain": a.domain, "seed": a.seed, "stop_ids": stops, "cap": cap,
              "checkpoints": {k: str(v) for k, v in ck.items()}, "result": res,
              "env": {"node": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID"),
                      "cpus_on_node": os.environ.get("SLURM_CPUS_ON_NODE"),
                      "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                      "torch": torch.__version__, "evaluator": "eval_v2.py"}}

    if a.draft_latency:
        ref = build_draft_sd2(a.domain)
        result["draft_latency_ms"] = {"unadapted": draft_latency(ref, target, rows, a.draft_latency),
                                      a.method: draft_latency(draft, target, rows, a.draft_latency),
                                      "iters": a.draft_latency, "ctx_len": 512}
        log(f"draft latency (median ms): {result['draft_latency_ms']}")

    if a.method != "unadapted":
        ref_path = RESULTS / f"unadapted_{a.domain}_seed{a.seed}.json"
        assert ref_path.exists(), f"unadapted reference missing: {ref_path}"
        ref = json.loads(ref_path.read_text())["result"]
        ref_rows = {r["group_id"]: r for r in ref["rows"]}
        mism = [r["group_id"] for r in res["rows"] if r["sha1"] != ref_rows[r["group_id"]]["sha1"]]
        result["lossless_check"] = {"reference": str(ref_path), "prompts": len(res["rows"]),
                                    "identical": len(res["rows"]) - len(mism), "mismatched_group_ids": mism}
        result["speedup_vs_unadapted"] = res["tokens_per_second"] / ref["tokens_per_second"]
        log(f"speedup_vs_unadapted = {result['speedup_vs_unadapted']:.3f}x; "
            f"lossless check: {len(res['rows']) - len(mism)}/{len(res['rows'])} identical to unadapted"
            + ("" if not mism else f"  WARNING mismatches: {mism[:10]}"))

    out_path.write_text(json.dumps(result, indent=2))
    log(f"wrote {out_path}")


if __name__ == "__main__":
    main()
