"""Rank / conditioning of every available drafter fusion matrix (fc.weight), per stream block and whole (CPU, FP64).
numerical rank tolerance = sigma_max * max(dim) * eps_fp32 (same as fusion_spectra.py)."""
import json, sys
import numpy as np, torch
from safetensors import safe_open
FILES = {
 'Qwen3-4B DFlash': '/scratch/node08/yashas.kotre/spec_decode/model_staging/dflash_qwen3_4b/draft/model.safetensors',
 'Qwen3-8B DFlash': '/scratch/node08/yashas.kotre/spec_decode/model_staging/dflash_qwen3_8b/draft/model.safetensors',
 'Llama-3.1-8B DFlash': '/scratch/node08/yashas.kotre/spec_decode/model_staging/phase2_llama/llama8-draft/model.safetensors',
 'Qwen3-4B EAGLE-3': '/scratch/node08/yashas.kotre/spec_decode/model_staging/eagle3_qwen3_4b/model.safetensors',
}
EPS32 = float(np.finfo(np.float32).eps)
def stats(M):
    M = M.double()
    if M.shape[1] > 2 * M.shape[0]:      # wide whole matrix: singular values = sqrt(eigenvalues of M M^T), FP64
        s = np.sqrt(np.clip(torch.linalg.eigvalsh(M @ M.T).numpy(), 0, None))[::-1]
    else:
        s = torch.linalg.svdvals(M).numpy()
    tol = s.max() * max(M.shape) * EPS32
    return dict(shape=list(M.shape), sigma_max=float(s.max()), sigma_min=float(s.min()), condition=float(s.max() / s.min()) if s.min() > 0 else None,
                numerical_rank=int((s > tol).sum()), full_rank=int(min(M.shape)), exactly_nonsingular=bool(s.min() > 0))
out = {}
for name, path in FILES.items():
    with safe_open(path, 'pt') as f:
        keys = [k for k in f.keys() if k.endswith('fc.weight')]
        W = f.get_tensor(keys[0]).float()
    d, c = W.shape
    k = c // d if c % d == 0 else None
    rec = dict(tensor=keys[0], whole=stats(W))
    if k:
        rec['blocks'] = [stats(W[:, i * d:(i + 1) * d]) for i in range(k)]
    out[name] = rec
    b = rec.get('blocks', [])
    print(f"{name}: fc {tuple(W.shape)}, {k} blocks | blocks nonsingular {all(x['exactly_nonsingular'] for x in b)} | "
          f"block sigma_min {min(x['sigma_min'] for x in b):.2e}-{max(x['sigma_min'] for x in b):.2e} | "
          f"block numerical rank {min(x['numerical_rank'] for x in b)}-{max(x['numerical_rank'] for x in b)}/{d} | "
          f"block kappa {min(x['condition'] for x in b):.1e}-{max(x['condition'] for x in b):.1e} | "
          f"whole rank {rec['whole']['numerical_rank']}/{rec['whole']['full_rank']} kappa {rec['whole']['condition']:.0f}", flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
