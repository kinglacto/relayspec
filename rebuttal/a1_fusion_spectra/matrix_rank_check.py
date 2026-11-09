"""Literal torch.linalg.matrix_rank (FP64, default tolerance) of every fusion matrix fc.weight and of its per-stream
square blocks.  python matrix_rank_check.py <out.json> <name>=<model.safetensors> ...  (CUDA if available, else CPU)"""
import hashlib, json, sys
import torch
from safetensors import safe_open
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
out = {}
for arg in sys.argv[2:]:
    name, path = arg.split('=', 1)
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    with safe_open(path, 'pt') as f:
        key = next(k for k in f.keys() if k.endswith('fc.weight'))
        W = f.get_tensor(key).to(dev, torch.float64)
    d, c = W.shape
    blocks = [int(torch.linalg.matrix_rank(W[:, i * d:(i + 1) * d])) for i in range(c // d)]
    whole = int(torch.linalg.matrix_rank(W))
    out[name] = dict(file=path, file_sha256=h.hexdigest(), tensor=key, shape=[d, c], device=dev, dtype='float64',
                     block_ranks=blocks, whole_rank=whole, all_full_rank=all(r == d for r in blocks) and whole == d)
    print(name, out[name], flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
