"""RelaySpec's own per-stream-map AUF fitting (paper section 3.2, Appendix
A.2), for the LoRA-fine-tuned-target scenario -- the Table 1 "Fine-tuned
target" group (gsm8k, kicad, nanocoder on Qwen3-4B; gsm8k_8b, codealpaca_8b
on Qwen3-8B). Mirrors train_auf.py's DDP/optimizer/schedule exactly (same
protocol per Appendix A.2: AdamW, zero weight decay, betas (0.9,0.999),
eps 1e-8, global grad clip 1, 5% warmup + cosine decay, global batch 8,
FP32 trainables + BF16 autocast, one epoch, peak LR 1e-4) -- only the
trained module differs (RelaySpec's K=5 per-stream maps instead of SD^2's
steering bias), reusing the exact same feature caches.
"""
import argparse
import json
import math
import os
import random
import time
import contextlib
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from build import build, export, load_feature_shards, feature_dim, ROOT

OUT = ROOT / "modules_relayspec"


def log(msg):
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def batches(domain, epoch, rank, world, anchors_cap=32):
    items = load_feature_shards(domain, "train")
    fdim = feature_dim(domain)
    rng = random.Random(42 + epoch)
    shards = [items[i:i + 32] for i in range(0, len(items), 32)]
    rng.shuffle(shards)
    from collections import OrderedDict
    cache = OrderedDict()
    for pi, entries in enumerate(shards):
        indices = list(range(len(entries)))
        rng.shuffle(indices)
        indices.sort(key=lambda i: entries[i]["length"] // 64)
        for start in range(0, len(indices), 2):
            if (pi * 16 + start // 2) % world != rank:
                continue
            ii = indices[start:start + 2]
            batch_entries = [entries[i] for i in ii]
            S = max(e["length"] for e in batch_entries)
            ids = torch.zeros((len(ii), S), dtype=torch.long)
            h = torch.zeros((len(ii), S, fdim), dtype=torch.bfloat16)
            mask = torch.zeros((len(ii), S))
            for j, e in enumerate(batch_entries):
                path = e["path"]
                if path not in cache:
                    cache[path] = torch.load(path, mmap=True, weights_only=True)
                    if len(cache) > 4:
                        cache.popitem(last=False)
                cache.move_to_end(path)
                x = cache[path]
                row = x["rows"][e["row"]]
                n = e["length"]
                ids[j, :n] = torch.tensor(row["full_ids"][:n])
                h[j, :n] = x["features"][e["row"]][:n]
                mask[j, len(row["prompt_token_ids"]):n] = 1
            yield ids.cuda(), h.cuda(), mask.cuda()


def main(a):
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    torch.manual_seed(a.seed)

    t0 = time.perf_counter()
    raw, maps = build(a.domain, num_anchors=a.anchors, method="relayspec")
    raw.train()
    model = DDP(raw, device_ids=[rank], broadcast_buffers=False)
    parameters = [p for p in maps.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in parameters)
    opt = torch.optim.AdamW(parameters, lr=a.lr, betas=(0.9, 0.999), eps=1e-8,
                             weight_decay=0, fused=True)

    n_examples = len(load_feature_shards(a.domain, "train"))
    total_steps = a.max_steps or (n_examples // 8) * a.epochs
    log(f"domain={a.domain} seed={a.seed} lr={a.lr} n_examples={n_examples} "
        f"total_steps={total_steps} trainable_params={n_params}")

    step, accum, loss_sum, num = 0, 0, 0.0, 0
    opt.zero_grad(set_to_none=True)
    history = []
    t_train = time.perf_counter()
    for epoch in range(a.epochs):
        for batch_index, (ids, h, mask) in enumerate(batches(a.domain, epoch, rank, world)):
            torch.manual_seed(a.seed * 1000 + epoch * 10000 + rank * 3000 + num)
            with model.no_sync() if accum == 0 else contextlib.nullcontext():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, acc, metrics = model(ids, h, mask, collect_detailed_metrics=False)
                assert torch.isfinite(loss)
                (loss / 2).backward()
            num += 1
            accum += 1
            loss_sum += float(loss.detach())
            if accum == 2:
                grad = torch.nn.utils.clip_grad_norm_(parameters, 1)
                assert torch.isfinite(grad)
                step += 1
                lr = a.lr * min(1, step / max(1, .05 * total_steps)) * .5 * (
                    1 + math.cos(math.pi * max(0, (step - .05 * total_steps) / (.95 * total_steps))))
                for g in opt.param_groups:
                    g["lr"] = lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                accum = 0
                if step % 20 == 0 and rank == 0:
                    log(f"step {step}/{total_steps} loss={loss_sum/num:.4f} "
                        f"lr={lr:.2e} elapsed={time.perf_counter()-t_train:.0f}s")
                if a.max_steps and step >= a.max_steps:
                    break
        if a.max_steps and step >= a.max_steps:
            break
        sums = torch.tensor([loss_sum, num], device="cuda")
        dist.all_reduce(sums)
        history.append({"epoch": epoch + 1, "mean_batch_loss": float(sums[0] / sums[1]),
                         "microbatches": int(sums[1]), "seconds": time.perf_counter() - t_train})
    dist.barrier()
    seconds = time.perf_counter() - t0
    if rank == 0:
        out = OUT / a.domain / f"seed{a.seed}"
        export(maps, out, method="relayspec")
        summary = {
            "domain": a.domain, "method": "relayspec", "objective": "AUF", "seed": a.seed, "lr": a.lr,
            "trainable_parameters": n_params, "optimizer_steps": step,
            "training_seconds": seconds, "training_gpu_hours": seconds * world / 3600,
            "world_size": world, "history": history,
            "peak_cuda_bytes_rank0": torch.cuda.max_memory_allocated(),
            "anchors_per_example": a.anchors, "epochs": a.epochs,
            "batch_per_gpu": 2, "gradient_accumulation": 2, "global_batch": 8,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        log(f"DONE domain={a.domain} seed={a.seed}: {seconds:.1f}s, "
            f"{seconds*world/3600:.3f} GPU-hours, peak_cuda_mb={torch.cuda.max_memory_allocated()/2**20:.0f}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True,
                    choices=["gsm8k", "kicad", "nanocoder", "gsm8k_8b", "codealpaca_8b"])
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--anchors", type=int, default=32)
    p.add_argument("--max-steps", type=int, default=0)
    main(p.parse_args())
