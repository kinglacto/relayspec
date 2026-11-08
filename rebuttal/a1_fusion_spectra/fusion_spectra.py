"""A1 (rebuttal): spectra of the frozen DFlash fusion blocks F_i.

Fetches only `fc.weight` from the released drafters with HTTP range requests on
model.safetensors (no full download), splits it into the five per-stream blocks
F_i (d_r x d_t), and reports singular values, numerical rank, condition number
and effective rank. Also reports the spectrum of F_i F_i^T, which is the
left-preconditioner that the map parameterization F_i(I + dW_i) applies to a
plain gradient step on the merged projection.

Output: fusion_spectra.json next to this script. CPU only.
"""
import json, struct, sys
from pathlib import Path
import numpy as np
import requests

OUT = Path(__file__).with_name('fusion_spectra.json')
DRAFTERS = {
    'Qwen3-4B DFlash': ('z-lab/Qwen3-4B-DFlash-b16', 'b74e3a329c4d963783143b1e970d95b002be72bd'),
    'Qwen3-8B DFlash': ('z-lab/Qwen3-8B-DFlash-b16', '9b41424b7109f9c5413454f481b09a82b85333f4'),
}
TENSOR = 'fc.weight'


def fetch_tensor(repo, rev, name):
    url = f'https://huggingface.co/{repo}/resolve/{rev}/model.safetensors'
    head = requests.get(url, headers={'Range': 'bytes=0-7'}, timeout=60, allow_redirects=True)
    head.raise_for_status()
    n = struct.unpack('<Q', head.content[:8])[0]
    meta = json.loads(requests.get(url, headers={'Range': f'bytes=8-{7 + n}'}, timeout=60).content)
    info = meta[name]
    assert info['dtype'] == 'BF16', info['dtype']
    a, b = info['data_offsets']
    raw = requests.get(url, headers={'Range': f'bytes={8 + n + a}-{8 + n + b - 1}'}, timeout=600).content
    assert len(raw) == b - a, (len(raw), b - a)
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16  # BF16 -> FP32 bit pattern
    return u16.view(np.float32).reshape(info['shape']).astype(np.float64)


def stats(s, d):
    tol = s.max() * max(d) * np.finfo(np.float32).eps
    p = s / s.sum()
    return {
        'sigma_max': float(s.max()), 'sigma_min': float(s.min()),
        'condition_number': float(s.max() / s.min()),
        'numerical_rank': int((s > tol).sum()), 'full_rank': int(min(d)),
        'effective_rank_entropy': float(np.exp(-(p * np.log(p)).sum())),
        'sigma_quantiles': {q: float(np.quantile(s, q)) for q in (0.01, 0.1, 0.5, 0.9, 0.99)},
        'preconditioner_FFt_condition_number': float((s.max() / s.min()) ** 2),
        'n_sigma_below_1pct_of_max': int((s < 0.01 * s.max()).sum()),
    }


def main():
    res = {}
    for label, (repo, rev) in DRAFTERS.items():
        W = fetch_tensor(repo, rev, TENSOR)
        d_r, cols = W.shape
        k = 5
        d_t = cols // k
        blocks = []
        for i in range(k):
            F = W[:, i * d_t:(i + 1) * d_t]
            s = np.linalg.svd(F, compute_uv=False)
            blocks.append({'stream': i, 'shape': [d_r, d_t], 'frobenius': float(np.linalg.norm(F)), **stats(s, F.shape)})
        s_all = np.linalg.svd(W, compute_uv=False)
        res[label] = {'repo': repo, 'revision': rev, 'tensor': TENSOR, 'shape': [d_r, cols],
                      'blocks': blocks, 'full_fc': stats(s_all, W.shape)}
        print(label, [(b['numerical_rank'], round(b['condition_number'], 1)) for b in blocks], file=sys.stderr)
    OUT.write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
