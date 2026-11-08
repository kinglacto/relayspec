#!/usr/bin/env python3
"""Stage the L1 node assets that are not in the code bundle (CPU only, 2 cores; run inside a Slurm allocation).
Extends the rebuttal/runs/node_stage_20261106/stage_models.py pattern (pinned revision download, SHA-256 required).

  python rebuttal/runs/l1_lora_sweep_20261107/stage_assets.py --root /tmp/yashas.kotre/spec_decode

1. Target LoRA adapters, at the paths and with exactly the file set that every paper 4B evaluation contract hashed
   (artifact_sha256; evaluate.py's asset_pins globs *.safetensors/*.bin/*.model/*.json/*.txt/*.jinja, so no other
   file of those types may be present in an adapter directory):
     model_staging/qwen3_4b_math_lora_20260906/math_grpo  witcheer/qwen3-4b-gsm8k-grpo@f52e1ed1 (weights);
                         adapter_config.json, source_info.json, validation.json from local_meta/ (local bookkeeping)
     experiments/dflash_kicad_mechanism_20260908/adapter  AbijahKaj/qwen3-4b-kicad-netlist@ba1878e0
     experiments/dflash_nanocoder_20260909/adapter        usernamebetter/nanocoder-v1@f078bfc2
2. Evaluation/warmup prompt files at experiments/dflash_auf32_20260912/setup/<d>_{eval,train}.json, copied from
   /home/yashas.kotre/spec_decode/transfer_staging/full_maps_nano/family/setup/ (same SHA-256 as the paper contracts'
   eval_sha / warmup_sha).
3. KiCad E2 token shards: 256 files from the 2026-10-06 Turing backup of eagle_repeats_20260925/sources, copied to
   <package>/s1/kicad_sources/ and checked against the stage audits (data/reference/eagle_stage_kicad_subset*.json).
4. Re-hashes the already staged 4B target and draft (expected hashes of node_stage_20261106).
Writes <root>/model_staging/l1_stage_receipt.json (every job checks it exists). Idempotent and resumable.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l1  # noqa: E402

ADAPTERS = {
    'model_staging/qwen3_4b_math_lora_20260906/math_grpo': dict(
        repo='witcheer/qwen3-4b-gsm8k-grpo', revision='f52e1ed1b3accd404d37a9621db0536dd99bdfc5',
        hf={'adapter_model.safetensors': '2968014ca16ebf6d4041992d3016e9c28fb91f1eb608cba48f7b3e6d7af59196'},
        local={'adapter_config.json': '620a780c771fb845bd4cfc02e61a2c712bf815af8a22285853b8e3f11ba3c753',
               'source_info.json': '13f6bc48a56a5ece331f40ef666e0ca2667db579738d00e9dc782f1c9db13a27',
               'validation.json': 'aa91a117bc279f61c3f05fea4843003de8e87b475906dfca3a65601a2978d8ba'}),
    'experiments/dflash_kicad_mechanism_20260908/adapter': dict(
        repo='AbijahKaj/qwen3-4b-kicad-netlist', revision='ba1878e0777bf02c22bcef1c3e9b79095181d455',
        hf={'adapter_config.json': '2423f56bc3da3d7e57e5e068d37eedb61e3458b8e671ee473345edc0c276cb18',
            'adapter_model.safetensors': 'e34767db26fc91e0cab56bd4f1c454554f51932a2719e04db1bf394c69c4be9e',
            'chat_template.jinja': 'a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8',
            'tokenizer.json': 'e946ac23b6a68f7a2abbe7b3c22190673c6d3d159b85305268db51b2729ac68a',
            'tokenizer_config.json': '47bfa3e7727312946b29ac10d6dd0672d63cf7815b2a160b9523872040d2e536'}, local={}),
    'experiments/dflash_nanocoder_20260909/adapter': dict(
        repo='usernamebetter/nanocoder-v1', revision='f078bfc2722bdb7bf644906cc7d81662ab3de9d2',
        hf={'adapter_config.json': '9feee8c004aa5479216942d210876837641f801dd46c1b7109aa5f208795c15d',
            'adapter_model.safetensors': 'be16c5e8b90c335340029fca84e2d4f5fd9a70dfe91e7425b5fb7f945ec13e72',
            'chat_template.jinja': '96fd16d36fb085260f9eb1e717b2c4e6e8b9e75a5e6504f66c8d6b128d82784d',
            'tokenizer.json': '476870a1f2fb6f6a2759a6ede2383bf9d5d738f17844563b65c91965b722ae09',
            'tokenizer_config.json': 'b17c8a8c295ca68d7e8bf1ebdce6644666fa91dfe69dfa4bec85d918d33dcbcd'}, local={}),
}
SETUP_SRC = Path('/home/yashas.kotre/spec_decode/transfer_staging/full_maps_nano/family/setup')
SETUP = {  # experiments/dflash_auf32_20260912/setup/<name> : sha (paper eval_sha / warmup_sha)
    'math_eval.json': 'e0ef0088ca471b7d3b714b821ad5b27fc548ab88df8a66449649e08d5c7d49c4',
    'math_train.json': '5849d4734f951530351756cd583baf54df5dcd1a135fb74fd93b98d1f9322911',
    'kicad_eval.json': '776c763fa3dc62b07624b853af68d8723321c64727409f3ff7f51723d646bcf2',
    'kicad_train.json': '880406be2dd407c08a6c2abce15fc1ad7ddc500edae9c66fac74fb3d538e5425',
    'nanocoder_eval.json': 'ce2d3d0624de40d937bcf5ba5bba171d112de3a0e3d928408a649b237dee6334',
    'nanocoder_train.json': '7948b9d0ce3b2c32a35242790f234708c420fc59925a8d8e3259016ec11c1a6f',
}
KICAD_SRC = Path('/home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments/eagle_repeats_20260925/sources')
STAGED_4B = ['dflash_qwen3_4b/target', 'dflash_qwen3_4b/draft']


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''):
            h.update(c)
    return h.hexdigest()


def fetch(repo, rev, name, dest, token):
    import requests
    tmp = dest.with_suffix(dest.suffix + '.partial')
    for attempt in range(6):
        try:
            off = tmp.stat().st_size if tmp.exists() else 0
            hdr = {'Authorization': f'Bearer {token}'} if token else {}
            if off:
                hdr['Range'] = f'bytes={off}-'
            with requests.get(f'https://huggingface.co/{repo}/resolve/{rev}/{name}', headers=hdr, stream=True, timeout=(30, 120)) as r:
                r.raise_for_status()
                with tmp.open('ab' if off and r.status_code == 206 else 'wb') as f:
                    for c in r.iter_content(8 << 20):
                        f.write(c)
            tmp.replace(dest); return
        except Exception as e:  # noqa: BLE001
            if attempt == 5:
                raise
            print('retry', name, e, flush=True); time.sleep(10 * (attempt + 1))


def put(src, dest, want):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha(dest) == want:
        return
    shutil.copyfile(src, dest)
    got = sha(dest); assert got == want, f'HASH MISMATCH {dest}: {got} != {want}'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); a = ap.parse_args()
    common_l1.guard('stage_authorized')
    root = Path(a.root)
    tf = root / 'HF_TOKEN'
    token = os.environ.get('HF_TOKEN') or (tf.read_text().strip() if tf.exists() else None)
    receipt = dict(adapters={}, setup={}, kicad_sources={}, staged_4b={})
    for rel, spec in ADAPTERS.items():
        dst = root / rel; dst.mkdir(parents=True, exist_ok=True)
        for name, want in spec['hf'].items():
            target = dst / name
            if not (target.exists() and sha(target) == want):
                fetch(spec['repo'], spec['revision'], name, target, token)
            got = sha(target); assert got == want, f'HASH MISMATCH {rel}/{name}: {got} != {want}'
        for name, want in spec['local'].items():
            put(PKG / 'local_meta' / Path(rel).relative_to('model_staging') / name, dst / name, want)
        expected = dict(spec['hf'], **spec['local'])
        pinned_types = {'.safetensors', '.bin', '.model', '.json', '.txt', '.jinja'}
        present = {p.name for p in dst.iterdir() if p.is_file() and p.suffix in pinned_types}
        assert present == set(expected), f'{rel}: hashed file set {sorted(present)} != contract {sorted(expected)}'
        receipt['adapters'][rel] = dict(repo=spec['repo'], revision=spec['revision'], files=expected)
        print('ADAPTER_READY', rel, flush=True)
    for name, want in SETUP.items():
        put(SETUP_SRC / name, root / 'experiments/dflash_auf32_20260912/setup' / name, want)
        receipt['setup'][name] = want
    for s in (43, 44):
        audit = json.loads((PKG / f'data/reference/eagle_stage_kicad_subset{s}.json').read_text())
        for name, want in audit['shard_sha256'].items():
            put(KICAD_SRC / f'kicad_subset{s}' / name, PKG / f's1/kicad_sources/kicad_subset{s}' / name, want)
        receipt['kicad_sources'][s] = len(audit['shard_sha256'])
    exp = json.loads((PKG / 'data/reference/expected_4b_model_hashes.json').read_text())
    for d in STAGED_4B:
        for name, want in exp[d].items():
            got = sha(root / 'model_staging' / d / name); assert got == want, f'staged model changed {d}/{name}'
        receipt['staged_4b'][d] = exp[d]
    out = root / 'model_staging/l1_stage_receipt.json'
    out.write_text(json.dumps(receipt, indent=1) + '\n')
    common_l1.write(PKG / 'validation/stage_receipt.json', receipt)
    print('L1_STAGED_OK')


if __name__ == '__main__':
    main()
