#!/usr/bin/env python3
"""Re-stage the pinned models into <root>/model_staging on a compute node (node scratch was purged).

For each staged directory, downloads exactly the file set that the historical evaluations hashed
(expected_model_hashes.json, collected from the released evaluation contracts) at the pinned revision,
and requires every SHA-256 to match. Local-only bookkeeping files (download_manifest.json, ...) are copied
from local_meta/ in this package. Resumable; idempotent. CPU only (run inside a Slurm allocation).

Usage: python stage_models.py --root /tmp/yashas.kotre/spec_decode [--only dflash_qwen3_8b/target ...]
"""
import argparse, hashlib, json, os, shutil, time
from pathlib import Path
import requests

HERE = Path(__file__).resolve().parent
SPECS = {
    'dflash_qwen3_4b/target': ('Qwen/Qwen3-4B', '1cfa9a7208912126459214e8b04321603b3df60c'),
    'dflash_qwen3_4b/draft': ('z-lab/Qwen3-4B-DFlash-b16', 'b74e3a329c4d963783143b1e970d95b002be72bd'),
    'dflash_qwen3_8b/target': ('Qwen/Qwen3-8B', 'b968826d9c46dd6066d109eabc6255188de91218'),
    'dflash_qwen3_8b/draft': ('z-lab/Qwen3-8B-DFlash-b16', '9b41424b7109f9c5413454f481b09a82b85333f4'),
    'phase2_llama/llama8-source': ('unsloth/Llama-3.1-8B-Instruct', '4699cc75b550f9c6f3173fb80f4703b62d946aa5'),
    'phase2_llama/llama8-draft': ('z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat', 'd3af30def9601abdd10810aba220d692f0e803f0'),
}
LOCAL_ONLY = {'download_manifest.json', 'source_info.json', 'validation.json'}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''): h.update(c)
    return h.hexdigest()


def fetch(repo, rev, name, dest, token):
    tmp = dest.with_suffix(dest.suffix + '.partial')
    for attempt in range(6):
        try:
            off = tmp.stat().st_size if tmp.exists() else 0
            hdr = {'Authorization': f'Bearer {token}'} if token else {}
            if off: hdr['Range'] = f'bytes={off}-'
            with requests.get(f'https://huggingface.co/{repo}/resolve/{rev}/{name}', headers=hdr, stream=True, timeout=(30, 120)) as r:
                r.raise_for_status()
                with tmp.open('ab' if off and r.status_code == 206 else 'wb') as f:
                    for c in r.iter_content(8 << 20): f.write(c)
            tmp.replace(dest); return
        except Exception as e:
            if attempt == 5: raise
            print('retry', name, e, flush=True); time.sleep(10 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    expected = json.loads((HERE / 'expected_model_hashes.json').read_text())
    token = os.environ.get('HF_TOKEN') or (Path(a.root) / 'HF_TOKEN').read_text().strip() if (Path(a.root) / 'HF_TOKEN').exists() else os.environ.get('HF_TOKEN')
    receipt = {}
    for d, (repo, rev) in SPECS.items():
        if a.only and d not in a.only: continue
        dst = Path(a.root) / 'model_staging' / d; dst.mkdir(parents=True, exist_ok=True)
        names = sorted(k.rsplit('/', 1)[1] for k in expected if k.rsplit('/', 1)[0] == d)
        assert names, d
        for name in names:
            want, target = expected[f'{d}/{name}'], dst / name
            if target.exists() and sha(target) == want: continue
            if name in LOCAL_ONLY:
                shutil.copyfile(HERE / 'local_meta' / d / name, target)
            else:
                fetch(repo, rev, name, target, token)
            got = sha(target)
            assert got == want, f'HASH MISMATCH {d}/{name}: {got} != {want}'
            print('READY', d, name, target.stat().st_size, flush=True)
        receipt[d] = dict(repo=repo, revision=rev, files={n: expected[f'{d}/{n}'] for n in names})
    out = Path(a.root) / 'model_staging' / 'rebuttal_stage_receipt.json'
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev.update(receipt); out.write_text(json.dumps(prev, indent=1) + '\n')
    print('STAGED_OK', sorted(receipt))


if __name__ == '__main__':
    main()
