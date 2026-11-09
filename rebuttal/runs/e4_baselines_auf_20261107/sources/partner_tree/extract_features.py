"""Teacher-forced feature extraction: for each generated (prompt+response) row,
run the target(+LoRA) forward pass once with output_hidden_states=True and
save two caches from that single pass (no extra target compute needed):
  1. the 5-tap concatenated context (taps at layers [1,9,17,25,33], matching
     DFlash's own extract_context_feature convention), (seq_len, 12800) BF16,
     for SD^2/RelaySpec's AUF objective;
  2. the target's final post-norm hidden state (hidden_states[-1]),
     (seq_len, 2560) BF16, for the KL objective's target distribution pi_V
     (recovered via self.lm_head at train time -- no logits cache needed).

--worker/--workers shards by contiguous row range so this can run 4-way
parallel on one node (each worker owns disjoint rows, writes its own shard
files, no coordination needed).
"""
import argparse
import json
import math
import time
import resource
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ROOT = Path.home() / "sd2_baseline"
RESPONSES = ROOT / "data" / "responses"
# Feature tensors are large (dense per-position); home has a 50GB quota, so
# these live on node-local scratch instead (only valid when running an actual
# job on node07 -- /scratch/node07/... from the master is a read-only view of
# this same path, not writable).
OUT_5TAP = Path("/tmp/mukund.hebbar/sd2_features")
OUT_TARGET_HIDDEN = Path("/tmp/mukund.hebbar/sd2_target_hidden")
OUT_5TAP.mkdir(parents=True, exist_ok=True)
OUT_TARGET_HIDDEN.mkdir(parents=True, exist_ok=True)

TARGET_PATH = ROOT / "model_staging" / "dflash_qwen3_4b" / "target"
ADAPTERS = {
    "gsm8k": ROOT / "model_staging" / "adapters" / "gsm8k",
    "kicad": ROOT / "model_staging" / "adapters" / "kicad",
    "nanocoder": ROOT / "model_staging" / "adapters" / "nanocoder",
}
TAP_LAYERS = [1, 9, 17, 25, 33]
TAP_OFFSET = 1  # matches extract_context_feature's hidden_states[layer_id + offset]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["gsm8k", "kicad", "nanocoder"])
    ap.add_argument("--split", default="train", choices=["train", "eval"])
    ap.add_argument("--shard-size", type=int, default=64)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--target-hidden-only", action="store_true",
                     help="skip the 5-tap cache (e.g. kicad, where it already exists and is "
                          "correct -- only the new target-hidden cache for KL needs building)")
    args = ap.parse_args()
    assert 0 <= args.worker < args.workers

    t0 = time.perf_counter()
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(TARGET_PATH)
    base = AutoModelForCausalLM.from_pretrained(TARGET_PATH, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, ADAPTERS[args.domain]).merge_and_unload()
    model.to(device).eval()
    log(f"model loaded in {time.perf_counter()-t0:.1f}s")

    all_rows = json.loads((RESPONSES / f"{args.domain}_{args.split}.json").read_text())
    total_all = len(all_rows)
    per_worker = math.ceil(total_all / args.workers)
    lo = args.worker * per_worker
    hi = min(total_all, lo + per_worker)
    rows = all_rows[lo:hi]
    total = len(rows)
    log(f"{total_all} rows total for domain={args.domain} split={args.split}; "
        f"worker {args.worker}/{args.workers} owns rows [{lo}:{hi}) = {total}")

    tag = f"w{args.worker}"
    out_dir_5tap = OUT_5TAP / args.domain
    out_dir_th = OUT_TARGET_HIDDEN / args.domain
    out_dir_5tap.mkdir(parents=True, exist_ok=True)
    out_dir_th.mkdir(parents=True, exist_ok=True)

    def shard_glob(out_dir):
        return sorted(out_dir.glob(f"{args.split}_shard*_{tag}.pt"))

    resume_dir = out_dir_th if args.target_hidden_only else out_dir_5tap
    existing = shard_glob(resume_dir)
    counted, good_shards = 0, 0
    for p in existing:
        try:
            n = len(torch.load(p, weights_only=True, mmap=True)["rows"])
        except Exception as e:
            log(f"  discarding unreadable shard {p.name} ({type(e).__name__}), will regenerate")
            p.unlink()
            continue
        if n < args.shard_size:
            log(f"  discarding short shard {p.name} ({n}/{args.shard_size} rows), will regenerate")
            p.unlink()
            continue
        counted += n
        good_shards += 1
    n_done = counted
    shard_idx = good_shards
    if n_done:
        log(f"  resuming: {n_done} rows already done in {shard_idx} shards")
    rows = rows[n_done:]

    shard_rows, shard_5tap, shard_th = [], [], []
    for row in rows:
        ids = torch.tensor([row["full_ids"]], device=device)
        with torch.inference_mode():
            out = model(ids, output_hidden_states=True, use_cache=False)
        feat_th = out.hidden_states[-1][0].to(torch.bfloat16).cpu()  # (seq_len, 2560)
        assert feat_th.shape == (len(row["full_ids"]), 2560)
        if not args.target_hidden_only:
            selected = [out.hidden_states[layer_id + TAP_OFFSET][0] for layer_id in TAP_LAYERS]
            feat_5tap = torch.cat(selected, dim=-1).to(torch.bfloat16).cpu()  # (seq_len, 12800)
            assert feat_5tap.shape == (len(row["full_ids"]), 5 * 2560)
        shard_rows.append(row)
        if not args.target_hidden_only:
            shard_5tap.append(feat_5tap)
        shard_th.append(feat_th)
        n_done += 1
        if len(shard_rows) >= args.shard_size or n_done == total:
            path_th = out_dir_th / f"{args.split}_shard{shard_idx:04d}_{tag}.pt"
            torch.save({"rows": shard_rows, "features": shard_th}, path_th)
            msg = f"  wrote {path_th.name}"
            if not args.target_hidden_only:
                path_5tap = out_dir_5tap / f"{args.split}_shard{shard_idx:04d}_{tag}.pt"
                torch.save({"rows": shard_rows, "features": shard_5tap}, path_5tap)
                msg = f"  wrote {path_5tap.name} + target_hidden twin"
            log(f"{msg} ({len(shard_rows)} rows), progress {n_done}/{total}, "
                f"peak RSS {peak_rss_mb():.0f} MB, "
                f"peak CUDA {torch.cuda.max_memory_allocated()/2**20:.0f} MB")
            shard_rows, shard_5tap, shard_th = [], [], []
            shard_idx += 1

    dt = time.perf_counter() - t0
    log(f"DONE domain={args.domain} split={args.split} worker={args.worker}: {n_done} rows featurized "
        f"in {dt:.1f}s ({dt/max(n_done,1):.2f}s/row), peak_rss_mb={peak_rss_mb():.0f}, "
        f"peak_cuda_mb={torch.cuda.max_memory_allocated()/2**20:.0f}")


if __name__ == "__main__":
    main()
