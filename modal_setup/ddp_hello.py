#!/usr/bin/env python3
"""2-GPU torch.distributed smoke test (launch with: torchrun --nproc_per_node 2 ddp_hello.py).

Checks: NCCL init, a correctness all-reduce, an all-reduce bandwidth estimate (128 MiB bf16),
and 20 DDP optimizer steps on a toy MLP followed by a cross-rank parameter-equality check.
Rank 0 prints one line starting with DDP_RESULT followed by JSON.
"""
import json, os, time
import torch
import torch.distributed as dist


def main():
    t0 = time.perf_counter()
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    init_s = time.perf_counter() - t0

    x = torch.full((4,), float(rank + 1), device='cuda')
    dist.all_reduce(x)
    allreduce_ok = bool(torch.allclose(x, torch.full_like(x, world * (world + 1) / 2)))

    t = torch.ones(64 * 1024 * 1024, device='cuda', dtype=torch.bfloat16)  # 128 MiB
    for _ in range(3):
        dist.all_reduce(t)
    torch.cuda.synchronize(); s = time.perf_counter(); n = 10
    for _ in range(n):
        dist.all_reduce(t)
    torch.cuda.synchronize(); dt = (time.perf_counter() - s) / n
    busbw = t.numel() * 2 * 2 * (world - 1) / world / dt / 1e9

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(1024, 4096), torch.nn.GELU(), torch.nn.Linear(4096, 1024)).cuda()
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local])
    opt = torch.optim.AdamW(ddp.parameters(), 1e-3)
    losses = []
    for step in range(20):
        g = torch.Generator(device='cuda').manual_seed(rank * 1000 + step)  # different data per rank
        xb = torch.randn(64, 1024, device='cuda', generator=g)
        loss = (ddp(xb) - xb).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
    p = torch.cat([q.detach().flatten() for q in model.parameters()])
    ref = p.clone(); dist.broadcast(ref, 0)
    same = torch.tensor([int(torch.equal(p, ref))], device='cuda')
    dist.all_reduce(same, op=dist.ReduceOp.MIN)

    if rank == 0:
        print('DDP_RESULT ' + json.dumps(dict(
            world_size=world, backend=dist.get_backend(), gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            torch=torch.__version__, cuda=torch.version.cuda, nccl='.'.join(map(str, torch.cuda.nccl.version())),
            init_seconds=round(init_s, 3), allreduce_correct=allreduce_ok,
            allreduce_128MiB_ms=round(dt * 1e3, 3), allreduce_busbw_GBps=round(busbw, 1),
            ddp_steps=20, ddp_loss_first=round(losses[0], 5), ddp_loss_last=round(losses[-1], 5),
            ddp_params_identical_across_ranks=bool(same.item()), total_seconds=round(time.perf_counter() - t0, 2))), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
