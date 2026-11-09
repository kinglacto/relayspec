#!/usr/bin/env python3
"""G0: stage the paper's two Qwen3-8B target LoRAs (E9's pinned specification, copied verbatim: stage_adapters.EIGHT_B =
the file sets and SHA-256 the paper's 8B evaluation contracts hashed; download_manifest.json = byte copies of E9 local_meta in local_meta/).

  1. login node (network; no Slurm; writes only below ~/spec_decode/rebuttal/x5_stage/):
       ~/.venv/bin/python <bundle>/rebuttal/runs/x5_qwen8b_lr_20261109/x5_stage.py --login
  2. node09 (Slurm CPU job):  python x5_stage.py --node --root /tmp/yashas.kotre/spec_decode
     copies into <root>/model_staging/qwen3_8b_loras/<name>/, re-hashes every file, requires the exact hashed file set
     (evaluate.py asset_pins globs *.safetensors/*.bin/*.model/*.json/*.txt/*.jinja), re-hashes the staged Qwen3-8B
     target and drafter against node_stage_20261106/expected_model_hashes.json, and writes
     <root>/model_staging/x5_stage_receipt.json + validation/stage_receipt.json. Idempotent (never overwrites a
     file whose hash already matches; a mismatching existing file is an error, never replaced)."""
import argparse, json, os, shutil, sys, time
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x5_common as X  # noqa: E402
EXPECTED = X.ROOT / 'rebuttal/runs/node_stage_20261106/expected_model_hashes.json'
# VERBATIM copy of e9_new_targets_20261107/stage_adapters.py EIGHT_B, PINNED_TYPES and fetch() (test_cpu.py T7 checks
# that the copies are byte-identical to E9's source and that local_meta/ equals E9's local_meta/).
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
    if dest.exists():
        got = X.sha(dest)
        assert got == want, f'existing {dest} has {got} != {want}; not replaced'
        return
    tmp = dest.with_suffix(dest.suffix + '.partial')
    shutil.copyfile(src, tmp)
    assert X.sha(tmp) == want, f'HASH MISMATCH {dest}'
    os.replace(tmp, dest)


def login():
    X.guard('x5_stage_authorized', slurm=False)
    token = os.environ.get('HF_TOKEN')
    receipt = {}
    for rel, s in EIGHT_B.items():
        dst = X.LOGIN_STAGE / rel
        dst.mkdir(parents=True, exist_ok=True)
        for name, want in s['hf'].items():
            target = dst / name
            if not target.exists():
                fetch(s['repo'], s['revision'], f"{s['subfolder']}/{name}".lstrip('/'), target, token)
            got = X.sha(target)
            assert got == want, f'HASH MISMATCH {rel}/{name}: {got} != {want}'
        for name, want in s['local'].items():
            put(PKG / 'local_meta' / Path(rel).relative_to('model_staging') / name, dst / name, want)
        receipt[rel] = dict(repo=s['repo'], revision=s['revision'], subfolder=s['subfolder'], files=dict(s['hf'], **s['local']))
        print('LOGIN_READY', rel, flush=True)
    (X.LOGIN_STAGE / 'login_receipt.json').write_text(json.dumps(receipt, indent=1) + '\n')
    print('X5_LOGIN_STAGED_OK')


def node(root):
    X.guard('x5_stage_authorized')
    receipt = dict(adapters={}, staged_models={})
    for rel, s in EIGHT_B.items():
        files = dict(s['hf'], **s['local'])
        for name, want in files.items():
            put(X.LOGIN_STAGE / rel / name, root / rel / name, want)
        present = {p.name for p in (root / rel).iterdir() if p.is_file() and p.suffix in PINNED_TYPES}
        assert present == set(files), f'{rel}: hashed file set {sorted(present)} != expected {sorted(files)}'
        receipt['adapters'][rel] = dict(repo=s['repo'], revision=s['revision'], files=files)
        print('ADAPTER_READY', rel, flush=True)
    exp = json.loads(EXPECTED.read_text())
    for d in ['dflash_qwen3_8b/target', 'dflash_qwen3_8b/draft']:
        names = {k.rsplit('/', 1)[1]: v for k, v in exp.items() if k.rsplit('/', 1)[0] == d}
        assert names, d
        for name, want in names.items():
            assert X.sha(root / 'model_staging' / d / name) == want, f'staged model changed {d}/{name}'
        receipt['staged_models'][d] = names
        print('MODEL_OK', d, len(names), 'files', flush=True)
    receipt['job'] = os.environ.get('SLURM_JOB_ID')
    (root / 'model_staging/x5_stage_receipt.json').write_text(json.dumps(receipt, indent=1) + '\n')
    X.write(PKG / 'validation/stage_receipt.json', receipt)
    print('X5_STAGED_OK')


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--login', action='store_true'); g.add_argument('--node', action='store_true')
    ap.add_argument('--root')
    a = ap.parse_args()
    login() if a.login else node(Path(a.root))


if __name__ == '__main__':
    main()
