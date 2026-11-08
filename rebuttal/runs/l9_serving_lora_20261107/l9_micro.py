#!/usr/bin/env python3
"""L9 micro-benchmark (1 GPU): adapter memory per target, swap cost, merge/fold cost and per-step adapter compute.

  l9_micro.py --bankset {dry,main} [--preflight]

Pre-registered measurements (README 2.3; every timing = median over repetitions after warmup, CUDA events or
torch.cuda.synchronize + perf_counter; FP32 math with TF32 disabled where FP32 is used):
  M1 memory   exact bytes per target: merged maps (2560 x 12800 BF16), unmerged maps (5 x 2560 x 2560 FP32 and BF16),
              drafter LoRA factors (BF16, r x 286,720), the body runtime's resident copy (A + 2B, query + context-KV
              projections) -- and the measured torch.cuda.memory_allocated() delta of placing one target on the GPU.
  M2 load     adapter file -> host (safetensors, page cache warm after the first read; first read reported apart)
              -> pinned host -> device (H2D copy), per target and representation; 5 / 20 repetitions.
  M3 install  device copy of a resident target into a bank slot (maps: one [2560,12800] slice; LoRA: 70 slices).
  M4 merge    maps fold [F_1 W_1, ..., F_5 W_5] on GPU (FP32 -> BF16; what a merged-per-target server does when a
              new target arrives as unmerged maps); LoRA merge W + 2BA for the 35 projections (FP32 -> BF16; a merged
              single-target drafter deployment) and the corresponding unmerge.
  M5 per-step adapter compute for R in {1,4,8,16,32} concurrent requests with mixed targets (round robin):
              context tokens = R x 8 (about one verified block per request), query tokens = R x 16:
                native fc GEMM; paper grouped bank (fusion_kernel.fused_bank, the served maps path);
                unmerged per-request maps (W_i per stream then F; the non-folded alternative, not served);
                drafter LoRA on vLLM Punica: 35 query projections (qkv / o / gate-up / down x 5 layers) +
                fused context-KV projection, plus the two per-step Punica metadata updates.
No serving, no model forward; inputs are random BF16 activations of the served shapes with the real bank tensors.
Output: micro/<bankset>/micro_<job>.json.
"""
import argparse
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_l9 as C  # noqa: E402

GROUPS = [('qkv', ['q_proj', 'k_proj', 'v_proj']), ('o', ['o_proj']), ('gate_up', ['gate_proj', 'up_proj']), ('down', ['down_proj'])]


def med(xs):
    return statistics.median(xs)


def cuda_time(fn, reps, warm):
    import torch
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        out.append(s.elapsed_time(e))
    return dict(median_ms=med(out), min_ms=min(out), reps=reps)


def wall_time(fn, reps):
    import torch
    out = []
    for _ in range(reps):
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); out.append(1000 * (time.perf_counter() - t))
    return dict(median_ms=med(out), min_ms=min(out), reps=reps)


def nbytes(ts):
    return int(sum(t.numel() * t.element_size() for t in ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bankset', choices=['dry', 'main'], required=True)
    ap.add_argument('--preflight', action='store_true')
    a = ap.parse_args()
    C.guard('preflight_authorized' if a.bankset == 'dry' else 'micro_authorized')
    rel = C.require_release(f'bind_{a.bankset}_release.json')
    import torch
    from safetensors.torch import load_file
    from vllm.config import LoRAConfig
    from vllm.lora.layers import LoRAMapping
    from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
    sys.path.insert(0, str(C.PEAK))
    from fusion_kernel import fused_bank   # the paper's served grouped-bank kernel (pinned)
    C.verify_pins()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    dev = torch.device('cuda')
    reps, warm = (5, 2) if a.preflight else (200, 20)
    banks = C.bankset_dir(a.bankset)
    receipt = C.read(banks / 'bind_receipt.json')
    for name, want in rel['files'].items():
        assert C.sha(banks / name) == want, name
    native = load_file(str(C.ROOT / C.DRAFT / 'model.safetensors'))
    fc = native['fc.weight'].to(dev)
    out = dict(bankset=a.bankset, preflight=a.preflight, job=os.environ.get('SLURM_JOB_ID'), gpu=torch.cuda.get_device_name(),
               torch=torch.__version__, bind_files=rel['files'], M1={}, M2={}, M3={}, M4={}, M5={})
    ranks = sorted(int(n.split('_r')[1].split('.')[0]) for n in rel['files'] if n.startswith('body_bank_r'))
    # ---------------- M1 memory -----------------
    tdir = banks / 'targets'
    for d in C.DOMAINS:
        row = {}
        merged = load_file(str(tdir / f'{d}_maps_merged.safetensors'))['fc.weight']
        row['maps_merged_bf16_bytes'] = nbytes([merged])
        if (tdir / f'{d}_maps_unmerged_fp32.safetensors').exists():
            un = load_file(str(tdir / f'{d}_maps_unmerged_fp32.safetensors'))
            row['maps_unmerged_fp32_bytes'] = nbytes(un.values())
            row['maps_unmerged_bf16_bytes'] = nbytes(un.values()) // 2
        for r in ranks:
            fac = load_file(str(tdir / f'{d}_body_r{r}.safetensors'))
            row[f'body_r{r}_factor_bytes'] = nbytes(fac.values())
            ctx_b = nbytes([v for k, v in fac.items() if k.endswith(('k_proj.lora_B', 'v_proj.lora_B'))])
            row[f'body_r{r}_runtime_resident_bytes'] = nbytes(fac.values()) + ctx_b   # + second 2B copy for context k/v
            torch.cuda.synchronize(); m0 = torch.cuda.memory_allocated()
            on = [v.to(dev) for v in fac.values()]; torch.cuda.synchronize()
            row[f'body_r{r}_measured_alloc_delta_bytes'] = torch.cuda.memory_allocated() - m0
            del on
        torch.cuda.synchronize(); m0 = torch.cuda.memory_allocated()
        g = merged.to(dev); torch.cuda.synchronize()
        row['maps_merged_measured_alloc_delta_bytes'] = torch.cuda.memory_allocated() - m0
        del g
        out['M1'][d] = row
    out['M1']['note'] = ('body runtime resident = factors (A shared, 2B materialised per projection object) + a second 2B copy '
                         'for the 10 context k/v projections (l9_body_runtime.Projection builds new B tensors)')
    # ---------------- M2 load / M3 install -----------------
    files = {'maps_merged': [tdir / f'{d}_maps_merged.safetensors' for d in C.DOMAINS]}
    if all((tdir / f'{d}_maps_unmerged_fp32.safetensors').exists() for d in C.DOMAINS):
        files['maps_unmerged_fp32'] = [tdir / f'{d}_maps_unmerged_fp32.safetensors' for d in C.DOMAINS]
    for r in ranks:
        files[f'body_r{r}'] = [tdir / f'{d}_body_r{r}.safetensors' for d in C.DOMAINS]
    for rep_name, paths in files.items():
        res = {}
        for d, p in zip(C.DOMAINS, paths):
            t = time.perf_counter(); host = load_file(str(p)); first = 1000 * (time.perf_counter() - t)
            loads = []
            for _ in range(min(reps, 5)):
                t = time.perf_counter(); host = load_file(str(p)); loads.append(1000 * (time.perf_counter() - t))
            pinned = {k: v.pin_memory() for k, v in host.items()}
            slots = {k: torch.empty_like(v, device=dev) for k, v in host.items()}

            def h2d():
                for k, v in pinned.items():
                    slots[k].copy_(v, non_blocking=True)
            resident = {k: v.to(dev) for k, v in host.items()}

            def d2d():
                for k, v in resident.items():
                    slots[k].copy_(v)
            res[d] = dict(bytes=nbytes(host.values()), tensors=len(host), first_read_ms=first, warm_read=dict(median_ms=med(loads), reps=len(loads)),
                          h2d_pinned=wall_time(h2d, min(reps, 20)), install_d2d=cuda_time(d2d, min(reps, 50), warm))
            del pinned, slots, resident, host
        out['M2'][rep_name] = res
    out['M3']['note'] = 'install_d2d inside M2 rows: copy of a resident target into a preallocated slot of the same layout'
    # ---------------- M4 fold / merge -----------------
    if 'maps_unmerged_fp32' in files:
        for d in C.DOMAINS:
            un = {k: v.to(dev) for k, v in load_file(str(tdir / f'{d}_maps_unmerged_fp32.safetensors')).items()}
            f32 = fc.float()

            def fold():
                return torch.cat([f32[:, i * 2560:(i + 1) * 2560] @ un[f'fc.A.{i}'] for i in range(5)], 1).bfloat16()
            out['M4'][f'maps_fold_{d}'] = wall_time(fold, min(reps, 20))
            got = fold(); want = load_file(str(tdir / f'{d}_maps_merged.safetensors'))['fc.weight'].to(dev)
            out['M4'][f'maps_fold_{d}']['relative_error_vs_export'] = float((got.float() - want.float()).norm() / want.float().norm())
    for r in ranks:
        for d in C.DOMAINS:
            fac = {k: v.to(dev) for k, v in load_file(str(tdir / f'{d}_body_r{r}.safetensors')).items()}
            mods = sorted({k.rsplit('.lora_', 1)[0] for k in fac})
            base = {m: native[m + '.weight'].to(dev) for m in mods}
            merged = {m: torch.empty_like(base[m]) for m in mods}

            def merge():
                for m in mods:
                    merged[m].copy_((base[m].float() + C.LORA_SCALE * (fac[m + '.lora_B'].float() @ fac[m + '.lora_A'].float())).bfloat16())

            def unmerge():
                for m in mods:
                    base[m].copy_((merged[m].float() - C.LORA_SCALE * (fac[m + '.lora_B'].float() @ fac[m + '.lora_A'].float())).bfloat16())
            out['M4'][f'body_r{r}_merge_{d}'] = wall_time(merge, min(reps, 20))
            out['M4'][f'body_r{r}_unmerge_{d}'] = wall_time(unmerge, min(reps, 20))
            del fac, base, merged
    # ---------------- M5 per-step adapter compute -----------------
    bank = torch.load(banks / 'triple_bank.pt', weights_only=True, map_location=dev)
    full_bank = torch.cat([fc[None], bank['weights']], 0).contiguous().bfloat16()
    unmerged = None
    if 'maps_unmerged_fp32' in files:
        unmerged = torch.stack([torch.stack([load_file(str(tdir / f'{d}_maps_unmerged_fp32.safetensors'))[f'fc.A.{i}'] for i in range(5)])
                                for d in C.DOMAINS]).to(dev).bfloat16()          # [3, 5, 2560, 2560]
    body = {}
    for r in ranks:
        b = torch.load(banks / f'body_bank_r{r}.pt', weights_only=True, map_location=dev)
        cfg = LoRAConfig(max_loras=3, max_lora_rank=r, max_cpu_loras=3)
        ctx_pw = PunicaWrapperGPU(8192, C.MAX_NUM_SEQS, dev, lora_config=cfg)
        q_pw = PunicaWrapperGPU(C.MAX_NUM_SEQS * 16, C.MAX_NUM_SEQS, dev, lora_config=cfg)
        projs, ctx = [], []
        for i in range(5):
            layer = b['layers'][str(i)]
            for _, names in GROUPS:
                projs.append(([layer[n]['A'].bfloat16().contiguous() for n in names], [(2 * layer[n]['B']).bfloat16().contiguous() for n in names]))
            ctx.append(layer['k_proj']); ctx.append(layer['v_proj'])
        ctx_proj = ([c['A'].bfloat16().contiguous() for c in ctx], [(2 * c['B']).bfloat16().contiguous() for c in ctx])
        body[r] = dict(ctx_pw=ctx_pw, q_pw=q_pw, projs=projs, ctx_proj=ctx_proj)

    def punica(pw, A, B, x, y, scratch):
        pw.add_shrink(scratch, x, tuple(A), 1.)
        pw.add_expand(y, scratch, tuple(B), tuple(t.shape[1] for t in B), add_inputs=True)

    for R in C.CLIENTS:
        n_ctx, n_q = 8 * R, 16 * R
        ids_req = [1 + (k % 3) for k in range(R)]
        ctx_ids = [i for i in ids_req for _ in range(8)]
        q_ids = [i for i in ids_req for _ in range(16)]
        h = torch.randn(n_ctx, 12800, device=dev, dtype=torch.bfloat16)
        gid = torch.tensor(ctx_ids, device=dev, dtype=torch.int64)
        row = dict(context_tokens=n_ctx, query_tokens=n_q,
                   native_fc=cuda_time(lambda: torch.nn.functional.linear(h, fc), reps, warm),
                   mapped_grouped_bank=cuda_time(lambda: fused_bank(h, full_bank, gid), reps, warm))
        if unmerged is not None:
            x5 = h.view(n_ctx, 5, 2560)

            def unmerged_maps():
                z = torch.empty_like(x5)
                for g in range(3):
                    sel = (gid == g + 1).nonzero().squeeze(1)
                    z[sel] = torch.einsum('nid,ide->nie', x5[sel], unmerged[g].transpose(1, 2))
                return torch.nn.functional.linear(z.view(n_ctx, 12800), fc)
            row['unmerged_per_request_maps_reference_impl'] = cuda_time(unmerged_maps, reps, warm)   # plain torch, not optimised
        for r, bd in body.items():
            def meta():
                bd['ctx_pw'].update_metadata(LoRAMapping(tuple(ctx_ids), tuple(ids_req), is_prefill=True), [1, 2, 3], 3, 151936)
                bd['q_pw'].update_metadata(LoRAMapping(tuple(q_ids), tuple(ids_req), is_prefill=True), [1, 2, 3], 3, 151936)
            meta()
            xs = {k: torch.randn(n_q, k, device=dev, dtype=torch.bfloat16) for k in (2560, 4096, 9728)}
            ys = [torch.zeros(n_q, sum(t.shape[1] for t in B), device=dev, dtype=torch.bfloat16) for _, B in bd['projs']]
            scr = torch.empty(3, n_q, r, device=dev, dtype=torch.float32)
            normed_ctx = torch.randn(n_ctx, 2560, device=dev, dtype=torch.bfloat16)
            y_ctx = torch.zeros(n_ctx, sum(t.shape[1] for t in bd['ctx_proj'][1]), device=dev, dtype=torch.bfloat16)
            scr_ctx = torch.empty(len(bd['ctx_proj'][0]), n_ctx, r, device=dev, dtype=torch.float32)

            def query_lora():
                for (A, B), y in zip(bd['projs'], ys):
                    punica(bd['q_pw'], A, B, xs[A[0].shape[-1]], y, scr[:len(A)])

            def ctx_lora():
                punica(bd['ctx_pw'], bd['ctx_proj'][0], bd['ctx_proj'][1], normed_ctx, y_ctx, scr_ctx)
            row[f'body_r{r}_query_projections'] = cuda_time(query_lora, reps, warm)
            row[f'body_r{r}_context_kv'] = cuda_time(ctx_lora, reps, warm)
            row[f'body_r{r}_metadata_updates'] = wall_time(meta, min(reps, 50))
        out['M5'][f'R{R}'] = row
    out['bind_receipt_dry_run_only'] = receipt.get('dry_run_only')
    out['wrapper_sha256'] = C.sha(__file__)
    dest = HERE / 'micro' / a.bankset / f"micro_{'preflight_' if a.preflight else ''}{out['job']}.json"
    C.write(dest, out)
    print('L9_MICRO_DONE', dest)


if __name__ == '__main__':
    main()
