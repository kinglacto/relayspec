#!/usr/bin/env python3
"""Stage the two E9 target adapters (and, for the optional 8B headroom runs, the paper's two Qwen3-8B adapters).

Two steps, because the Hugging Face Hub (and its large-file CDN) is reachable from the Turing LOGIN node but not
from node08 (the stage_models.py fetch pattern of node_stage_20261106, run where the network is):

  1. login node (no Slurm; network; writes only below ~/spec_decode/rebuttal/e9_stage/):
       ~/.venv/bin/python rebuttal_e9/stage_adapters.py --login [--headroom8b]
     downloads exactly the pinned files at the pinned revisions and requires every SHA-256 (Hub LFS object id for
     the weights = the value recorded here on 2026-11-07); writes e9_stage/login_receipt.json.
  2. node08 (Slurm CPU job, 2 CPUs; job stage_node):
       python stage_adapters.py --node --root /tmp/yashas.kotre/spec_decode [--headroom8b]
     copies the verified files from the NFS home into <root>/model_staging/e9_new_targets_20261107/<domain>/ (and
     <root>/model_staging/qwen3_8b_loras/<name>/ for --headroom8b, exactly the file sets the paper's 8B evaluation
     contracts hashed), re-checks every SHA-256 and the exact file set (evaluate.py's asset_pins globs *.safetensors/
     *.bin/*.model/*.json/*.txt/*.jinja, so nothing else may be present), re-hashes the staged Qwen3-4B (and 8B)
     target/draft against node_stage_20261106/expected_model_hashes.json, and writes
     <root>/model_staging/e9_stage_receipt.json + validation/stage_receipt.json. Idempotent and resumable.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_e9 import ROOT, TARGETS, ADAPTER, sha, write  # noqa: E402
import common_e9  # noqa: E402

LOGIN_STAGE = Path('/home/yashas.kotre/spec_decode/rebuttal/e9_stage')
EXPECTED = ROOT / 'rebuttal/runs/node_stage_20261106/expected_model_hashes.json'
# Qwen3-8B LoRA targets: file sets and SHA-256 exactly as the paper's 8B evaluation contracts hashed (artifact_sha256);
# download_manifest.json is local bookkeeping (local_meta/), every other file comes from the pinned Hub revision.
EIGHT_B = {
    'model_staging/qwen3_8b_loras/gsm8k_sumit_seed0': dict(
        repo='sumitdotml/lora-and-friends', revision='6c91e19043bb9c784b7f982f488a134f043dd944',
        subfolder='checkpoints/best-checkpoints/attention_only/seed-0/step-3169',
        hf={'adapter_config.json': 'f8e4c685bfebd9a8d125e2754bf58e060acbf0f780bb89618d589173fc76f825',
            'adapter_model.safetensors': 'a5e82c7937175c0b55c87cbd6687f8044bd772d1bcbe27c096be9023ebc2adf2'},
        local={'download_manifest.json': 'e485dbd4aef266622c33630f2736a51065be27a860f9964bd5618803c1384613'}),
    'model_staging/qwen3_8b_loras/codealpaca': dict(
        repo='lovepon/Qwen3-8B-code_alpaca-lora', revision='c0b5f6ed334666be14a09faf1d1363029ae13a76', subfolder='',
        hf={'adapter_config.json': '8c4f16b831fb015b2cfd9fa72627b8cb183e6b53e7ecf173306c9f8fc300d6bb',
            'adapter_model.safetensors': '175d3353b514d4737bcb96f07a5095154511d5314cd0ff2c46c58d9400a4cd60',
            'added_tokens.json': 'c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680',
            'chat_template.jinja': '87a2728cb8dc9fe424d624542f6060ec05a1d285ebbec578bb078900e33396b5',
            'merges.txt': '8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5',
            'special_tokens_map.json': '76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd',
            'tokenizer.json': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
            'tokenizer_config.json': 'cd5c1909da4950a610a9e3a6cb6763cff0381d91c6f0838855db8d5ae83d6c9f',
            'trainer_state.json': '26ee2c645a2111427c84fb9cf23dfdba57d0667033d2ffa4319fcae13a8f5d6a',
            'vocab.json': 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'},
        local={'download_manifest.json': '807eedd2bd54865f82ef56a3db5beee3969683fb6ad20f5b8cbbda3c2bfcefb8'}),
}
PINNED_TYPES = {'.safetensors', '.bin', '.model', '.json', '.txt', '.jinja'}


def specs(headroom8b):
    out = {ADAPTER[d]: dict(repo=t['repo'], revision=t['revision'], subfolder='', hf=t['files'], local={}) for d, t in TARGETS.items()}
    if headroom8b:
        out.update(EIGHT_B)
    return out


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
    got = sha(dest)
    assert got == want, f'HASH MISMATCH {dest}: {got} != {want}'


def login(headroom8b):
    common_e9.guard('stage_login_authorized', slurm=False)
    token = os.environ.get('HF_TOKEN')
    receipt = {}
    for rel, s in specs(headroom8b).items():
        dst = LOGIN_STAGE / rel
        dst.mkdir(parents=True, exist_ok=True)
        for name, want in s['hf'].items():
            target = dst / name
            if not (target.exists() and sha(target) == want):
                fetch(s['repo'], s['revision'], f"{s['subfolder']}/{name}".lstrip('/'), target, token)
            got = sha(target)
            assert got == want, f'HASH MISMATCH {rel}/{name}: {got} != {want}'
        for name, want in s['local'].items():
            put(PKG / 'local_meta' / Path(rel).relative_to('model_staging') / name, dst / name, want)
        receipt[rel] = dict(repo=s['repo'], revision=s['revision'], files=dict(s['hf'], **s['local']))
        print('LOGIN_READY', rel, flush=True)
    (LOGIN_STAGE / 'login_receipt.json').write_text(json.dumps(receipt, indent=1) + '\n')
    print('E9_LOGIN_STAGED_OK')


def node(root, headroom8b):
    common_e9.guard('stage_node_authorized')
    receipt = dict(adapters={}, staged_models={})
    for rel, s in specs(headroom8b).items():
        files = dict(s['hf'], **s['local'])
        for name, want in files.items():
            put(LOGIN_STAGE / rel / name, root / rel / name, want)
        present = {p.name for p in (root / rel).iterdir() if p.is_file() and p.suffix in PINNED_TYPES}
        assert present == set(files), f'{rel}: hashed file set {sorted(present)} != expected {sorted(files)}'
        receipt['adapters'][rel] = dict(repo=s['repo'], revision=s['revision'], files=files)
        print('ADAPTER_READY', rel, flush=True)
    exp = json.loads(EXPECTED.read_text())
    for d in ['dflash_qwen3_4b/target', 'dflash_qwen3_4b/draft'] + (['dflash_qwen3_8b/target', 'dflash_qwen3_8b/draft'] if headroom8b else []):
        names = {k.rsplit('/', 1)[1]: v for k, v in exp.items() if k.rsplit('/', 1)[0] == d}
        for name, want in names.items():
            assert sha(root / 'model_staging' / d / name) == want, f'staged model changed {d}/{name}'
        receipt['staged_models'][d] = names
    (root / 'model_staging/e9_stage_receipt.json').write_text(json.dumps(receipt, indent=1) + '\n')
    write(PKG / 'validation/stage_receipt.json', receipt)
    print('E9_STAGED_OK')


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--login', action='store_true'); g.add_argument('--node', action='store_true')
    ap.add_argument('--root'); ap.add_argument('--headroom8b', action='store_true')
    a = ap.parse_args()
    if a.login:
        login(a.headroom8b)
    else:
        node(Path(a.root), a.headroom8b)


if __name__ == '__main__':
    main()
