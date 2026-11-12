"""EAGLE-3 fusion-block rank/conditioning (2026-11-12): same quantities as UbxB Table A for DFlash.
EAGLE-3 fuses 3 target streams (low/mid/high) through fc: [d, 3d]; block i = fc[:, i*d:(i+1)*d]. Double precision."""
import json, os, glob
import torch
from safetensors import safe_open
out = {}
paths = {"Qwen3-4B EAGLE-3 (AngelSlim)": "/tmp/yashas.kotre/spec_decode/model_staging/eagle3_qwen3_4b/model.safetensors"}
for p in glob.glob("/tmp/yashas.kotre/**/*8B_eagle3*/**/*.safetensors", recursive=True)[:1]:
    paths["Qwen3-8B EAGLE-3 (AngelSlim)"] = p
for name, path in paths.items():
    with safe_open(path, "pt") as f:
        keys = list(f.keys())
        k = [x for x in keys if x.endswith("fc.weight")]
        W = f.get_tensor(k[0]).to(torch.float64)
    d = W.shape[0]
    rec = dict(path=path, key=k[0], fc_shape=list(W.shape), dtype_on_disk="bf16", blocks=[])
    for i in range(W.shape[1] // d):
        B = W[:, i*d:(i+1)*d]
        s = torch.linalg.svdvals(B)
        rec["blocks"].append(dict(block=i, rank=int(torch.linalg.matrix_rank(B)), size=d,
            sigma_max=float(s[0]), sigma_min=float(s[-1]), cond=float(s[0]/s[-1]),
            rank_rel1e3=int((s > 1e-3*s[0]).sum()), rank_rel1e4=int((s > 1e-4*s[0]).sum())))
    out[name] = rec
    print(json.dumps(rec, indent=1))
json.dump(out, open(os.path.expanduser("~/spec_decode/rebuttal/eagle_rank/eagle_rank.json"), "w"), indent=1)
