"""OmniDraft baseline fitting (omnidraft.py: rank-32/alpha-32 LoRA on every
DFlash drafter attention and MLP projection) with OmniDraft's reverse-KL
distillation, KL(q_drafter || p_target), for the LoRA-fine-tuned Qwen3-4B
targets. Copy of train_auf.py (same DDP data path, feature + target-hidden
caches, 4,096 rollouts, 32 anchors, global batch 8, one epoch = 512 updates,
FP32 trainables + BF16 autocast, grad clip 1), with OmniDraft's published
optimizer settings instead of ours: AdamW (0.9, 0.999), weight decay 0.01,
constant LR 1e-4, no warmup. p_target is the frozen target's distribution
from its cached final hidden state (teacher-forced on the saved response).

LoRA factors are exported to node-local scratch (lora.pt); summary.json is
also copied to home under modules_omnidraft/.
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

from build import build, load_feature_shards, feature_dim, build_target_hidden_index, ROOT
from omnidraft import lora_state, LORA_RANK, LORA_ALPHA

OUT = Path("/tmp/mukund.hebbar/omnidraft_ckpts")
OUT_SUMMARY = ROOT / "modules_omnidraft"


def log(msg):
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def batches(domain, epoch, rank, world, objective, anchors_cap=32, split="train"):
    items = load_feature_shards(domain, split)
    fdim = feature_dim(domain)
    dr = fdim // 5  # target-hidden width == one tap's width
    # Indexed by group_id, not by shard filename/position -- the target-hidden
    # cache is not guaranteed to share shard boundaries with the 5-tap cache
    # (e.g. kicad's 5-tap cache predates this run's worker-sharded
    # target-hidden extraction entirely). See build_target_hidden_index.
    th_index = build_target_hidden_index(domain, split) if objective in ("kl", "rkl") else None
    rng = random.Random(42 + epoch)
    shards = [items[i:i + 32] for i in range(0, len(items), 32)]
    rng.shuffle(shards)
    from collections import OrderedDict
    cache = OrderedDict()
    th_cache = OrderedDict()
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
            th = torch.zeros((len(ii), S, dr), dtype=torch.bfloat16) if objective in ("kl", "rkl") else None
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
                if objective in ("kl", "rkl"):
                    th_path, th_row = th_index[e["group_id"]]
                    if th_path not in th_cache:
                        th_cache[th_path] = torch.load(th_path, mmap=True, weights_only=True)
                        if len(th_cache) > 4:
                            th_cache.popitem(last=False)
                    th_cache.move_to_end(th_path)
                    th[j, :n] = th_cache[th_path]["features"][th_row][:n]
            if objective in ("kl", "rkl"):
                yield ids.cuda(), h.cuda(), mask.cuda(), th.cuda()
            else:
                yield ids.cuda(), h.cuda(), mask.cuda(), None


@torch.no_grad()
def eval_loss(model, domain, rank, world, objective):
    """One pass over the 128-prompt held-out eval-split feature cache (same
    shards eval_speedup.py's generation-based eval uses the *text* half of;
    this reuses the *feature* half, already extracted, so no generation or
    timing is involved). Used only as a convergence/sensitivity check -- has
    nothing to do with the reported speedup/tau eval."""
    model.eval()
    loss_sum, num = 0.0, 0
    for ids, h, mask, th in batches(domain, 0, rank, world, objective, split="eval"):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, acc, metrics = model(ids, h, mask, target_last_hidden_states=th, collect_detailed_metrics=False)
        loss_sum += float(loss.detach())
        num += 1
    model.train()
    t = torch.tensor([loss_sum, num], device="cuda")
    dist.all_reduce(t)
    return float(t[0] / t[1]) if t[1] > 0 else float("nan")


def main(a):
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    torch.manual_seed(a.seed)

    t0 = time.perf_counter()
    raw, steering = build(a.domain, num_anchors=a.anchors, method="omnidraft", objective=a.objective)
    raw.train()
    model = DDP(raw, device_ids=[rank], broadcast_buffers=False)
    parameters = [p for p in steering.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in parameters)
    opt = torch.optim.AdamW(parameters, lr=a.lr, betas=(0.9, 0.999), eps=1e-8,
                             weight_decay=a.weight_decay, fused=True)

    n_examples = len(load_feature_shards(a.domain, "train"))
    total_steps = a.max_steps or (n_examples // 8) * a.epochs
    log(f"domain={a.domain} objective={a.objective} seed={a.seed} lr={a.lr} n_examples={n_examples} "
        f"total_steps={total_steps} trainable_params={n_params}")

    # Global batch 8 = 2 per GPU x world x accum: accum 2 on two GPUs, 4 on one.
    grad_accum = 8 // (2 * world)
    step, accum, loss_sum, num = 0, 0, 0.0, 0
    opt.zero_grad(set_to_none=True)
    history = []
    val_history = []
    t_train = time.perf_counter()
    for epoch in range(a.epochs):
        for batch_index, (ids, h, mask, th) in enumerate(batches(a.domain, epoch, rank, world, a.objective)):
            torch.manual_seed(a.seed * 1000 + epoch * 10000 + rank * 3000 + num)
            with model.no_sync() if accum < grad_accum - 1 else contextlib.nullcontext():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, acc, metrics = model(
                        ids, h, mask, target_last_hidden_states=th, collect_detailed_metrics=False,
                    )
                assert torch.isfinite(loss)
                (loss / grad_accum).backward()
            num += 1
            accum += 1
            loss_sum += float(loss.detach())
            if accum == grad_accum:
                grad = torch.nn.utils.clip_grad_norm_(parameters, a.grad_clip)
                assert torch.isfinite(grad)
                step += 1
                lr = a.lr  # OmniDraft: constant LR, no warmup
                opt.step()
                opt.zero_grad(set_to_none=True)
                accum = 0
                if step % 20 == 0 and rank == 0:
                    log(f"step {step}/{total_steps} loss={loss_sum/num:.4f} "
                        f"lr={lr:.2e} elapsed={time.perf_counter()-t_train:.0f}s")
                if a.val_every and step % a.val_every == 0:
                    # Sensitivity check (is 1 epoch enough?) via held-out
                    # feature-cache loss -- not a generation/timing eval, and
                    # never touches eval_speedup.py's reported numbers.
                    v = eval_loss(model, a.domain, rank, world, a.objective)
                    val_history.append({"step": step, "val_loss": v})
                    if rank == 0:
                        log(f"  val_loss@step{step} = {v:.4f}")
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
        run_dir = f"{a.tag}_seed{a.seed}" if a.tag else f"seed{a.seed}"
        out = OUT / a.domain / run_dir
        assert not (out / "lora.pt").exists(), f"refusing to overwrite {out}"
        out.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().float().cpu().contiguous() for k, v in lora_state(raw.draft_model).items()},
                   out / "lora.pt")
        peak_mb = torch.cuda.max_memory_allocated() / 2**20
        summary = {
            "domain": a.domain, "method": "omnidraft", "tag": a.tag, "objective": a.objective.upper(), "seed": a.seed,
            "lr": a.lr, "lr_schedule": "constant, no warmup", "weight_decay": a.weight_decay,
            "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA, "grad_clip": a.grad_clip,
            "trainable_parameters": n_params, "optimizer_steps": step,
            "training_seconds": seconds, "training_gpu_hours": seconds * world / 3600,
            "world_size": world, "history": history, "val_history": val_history,
            "peak_cuda_bytes_rank0": torch.cuda.max_memory_allocated(), "peak_cuda_mb_rank0": peak_mb,
            "anchors_per_example": a.anchors, "epochs": a.epochs,
            "batch_per_gpu": 2, "gradient_accumulation": grad_accum, "global_batch": 2 * world * grad_accum,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        copy = OUT_SUMMARY / a.domain / run_dir
        copy.mkdir(parents=True, exist_ok=True)
        (copy / "summary.json").write_text(json.dumps(summary, indent=2))
        log(f"DONE domain={a.domain} objective={a.objective} seed={a.seed}: "
            f"{seconds:.1f}s, {seconds*world/3600:.3f} GPU-hours, peak_cuda_mb={peak_mb:.0f}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True, choices=["gsm8k", "kicad", "nanocoder"])
    p.add_argument("--objective", default="rkl", choices=["rkl", "kl"])
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--anchors", type=int, default=32)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--tag", default="", help="non-empty: write {tag}_seed{N} (e.g. 2-GPU timing runs), never seed{N}")
    p.add_argument("--val-every", type=int, default=0,
                    help="if >0, record held-out eval-split loss every N steps (convergence record only)")
    main(p.parse_args())
