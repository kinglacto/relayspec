"""Repackage yashas's cached Qwen3-8B feature cache (one .pt file per row,
read-only, under his scratch) into our own 64-row-shard format under
mukund.hebbar's own scratch space -- matching what build.py's
load_feature_shards()/train_auf.py's batches() already expect for the 4B
domains. Pure I/O repackaging, no recomputation: the manifest
(math_4096.json / codealpaca_4096.json) already lists every row's path.
"""
import argparse
import json
import time
from pathlib import Path

import torch

YASHAS_SRC = Path("/tmp/yashas.kotre/spec_decode/experiments/dflash_qwen8b_20260913")
OUT = Path("/tmp/mukund.hebbar/sd2_8b/sd2_features_8b")
DOMAIN_MANIFEST = {"gsm8k_8b": "math_4096.json", "codealpaca_8b": "codealpaca_4096.json"}
DOMAIN_SRC_DIR = {"gsm8k_8b": "math", "codealpaca_8b": "codealpaca"}
SHARD_SIZE = 64


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=list(DOMAIN_MANIFEST))
    args = ap.parse_args()

    t0 = time.perf_counter()
    manifest = json.loads((YASHAS_SRC / "setup" / DOMAIN_MANIFEST[args.domain]).read_text())
    items = manifest["items"]
    log(f"{args.domain}: {len(items)} items to repackage (read-only source: {YASHAS_SRC})")

    out_dir = OUT / args.domain
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_rows, shard_feats, shard_idx, n_done = [], [], 0, 0
    for item in items:
        src_path = Path(item["path"])
        d = torch.load(src_path, weights_only=True, mmap=True)
        row = d["rows"][item["row"]]
        feat = d["features"][item["row"]]
        shard_rows.append(row)
        shard_feats.append(feat)
        n_done += 1
        if len(shard_rows) >= SHARD_SIZE or n_done == len(items):
            path = out_dir / f"train_shard{shard_idx:04d}.pt"
            torch.save({"rows": shard_rows, "features": shard_feats}, path)
            log(f"  wrote {path.name} ({len(shard_rows)} rows), progress {n_done}/{len(items)}")
            shard_rows, shard_feats = [], []
            shard_idx += 1

    dt = time.perf_counter() - t0
    log(f"DONE domain={args.domain}: {n_done} rows repackaged into {shard_idx} shards in {dt:.1f}s")


if __name__ == "__main__":
    main()
