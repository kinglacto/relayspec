#!/usr/bin/env python3
"""Stage Llama-3.2-3B-Instruct (the E7 target, = configs/T3.json target) on node08 if Pending Turing check P-E7-1 shows it
missing or different. NOT RUN by the preparation. CPU job (2 CPUs/16G, network), guarded by stage_authorized.

  stage_llama3b.py [--root /tmp/yashas.kotre/spec_decode]

Downloads unsloth/Llama-3.2-3B-Instruct at the paper's pinned revision 006f5dcd1393c3add266de40994ba96225e9689d into
<root>/model_staging/phase2_llama/llama3-target (the path configs/T3.json names), refusing to overwrite a file whose
sha256 differs. Verified against the paper's pins (configs/T3.json required_pin_files: config.json + both weight shards).
Tokenizer / generation-config files have no pin in the repository: their sha256 are recorded in the receipt and must be
compared, before G1, with the hashes recorded by the paper's T3 runs (P-E7-1: T3 contracts or phase2 validation audit on
Turing) -- a mismatch stops the package. Writes <root>/model_staging/e7_llama3b_stage_receipt.json.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402

FILES = ['config.json', 'generation_config.json', 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors',
         'model.safetensors.index.json', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json']


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=E.NODE_ROOT); a = ap.parse_args()
    E.guard('stage_authorized')
    dest = Path(a.root) / E.LLAMA3B
    dest.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download
    receipt = dict(repo=E.LLAMA3B_REPO, revision=E.LLAMA3B_REVISION, files={}, pinned_ok={})
    for name in FILES:
        target = dest / name
        if not target.exists():
            tmp = hf_hub_download(E.LLAMA3B_REPO, name, revision=E.LLAMA3B_REVISION, local_dir=str(dest / '.download'))
            os.replace(tmp, target)
        digest = sha(target)
        receipt['files'][name] = digest
        if name in E.LLAMA3B_PINS:
            receipt['pinned_ok'][name] = digest == E.LLAMA3B_PINS[name]
            if digest != E.LLAMA3B_PINS[name]:
                raise SystemExit(f'{name}: sha256 {digest} != paper pin {E.LLAMA3B_PINS[name]}')
    out = Path(a.root) / 'model_staging/e7_llama3b_stage_receipt.json'
    out.write_text(json.dumps(receipt, indent=1) + '\n')
    print('LLAMA3B_STAGED', out)


if __name__ == '__main__':
    main()
