#!/usr/bin/env python3
"""E2a: fetch the pinned prompt sources for the fresh cohorts (CPU only).

Every source is the exact file/revision used by the historical cohorts
(experiments/dflash_phase2_20260913/validation_audit/shared/eval_provenance.json,
experiments/dflash_matched_domain_20260922/setup/data_contract.json,
experiments/fresh_cohort_20260925/download_sources.sh). Files are SHA-256 checked.

Large files stay outside the repository (SRC_DIR). LiveCodeBench test*.jsonl (~3 GB with
test cases) is streamed: each file is hashed in full while only the fields the historical
builder reads are kept (sources/lcb_light.jsonl, one line per problem, original file order).
"""
import hashlib, json, os, sys
from pathlib import Path
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC_DIR = Path(os.environ.get('E2A_SRC', '/tmp/claude-1000/e2a_sources'))
TOKEN = (ROOT / 'HF_TOKEN').read_text().strip()
H = {'Authorization': f'Bearer {TOKEN}'}
HF = 'https://huggingface.co'

FILES = {
    'gsm8k_test.parquet': ('datasets/openai/gsm8k', '740312add88f781978c0658806c59bc2815b9866',
                           'main/test-00000-of-00001.parquet', 'ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59'),
    'codealpaca_test.parquet': ('datasets/HuggingFaceH4/CodeAlpaca_20K', '798c567f69c8f4b12fc191015e59ee34e9afe00d',
                                'data/test-00000-of-00001.parquet', '107aa76954fc37887f5a63c54f47f1cab6da57e9b9d3e625492ca55353a6c807'),
    'ultrachat.jsonl': ('datasets/openbmb/UltraFeedback', '40b436560ca83a8dba36114c22ab3c66e43f6d5e',
                        'ultrachat.jsonl', '1955e9268ae30eeb414068c2fe482def21a76cbfa6b0a63f4319a8ab19f900ff'),
}
LCB = ('datasets/livecodebench/code_generation_lite', '0fe84c3912ea0c4d4a78037083943e8f0c4dd505', {
    'test.jsonl': ('2bd02b38beb48e8c46b5b9987095d999ff38cd8efc255ea5d58974317c48f63f', 400),
    'test2.jsonl': ('095df7c5daf15f882c51a9deb84085cff1e073495a5dbcf95015a564d485f3a3', 111),
    'test3.jsonl': ('28ed26cc83363ce3f1fe2d5fad9f8393077beb1907b167a31bd3b32f80801b79', 101),
    'test4.jsonl': ('d711138ddaebfcf5f8ec6a4283ee677298c0f5c5d374a235af92aaf0584510da', 101),
    'test5.jsonl': ('7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214', 167),
    'test6.jsonl': ('bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5', 175)})
LCB_KEEP = ['question_content', 'starter_code', 'platform', 'question_id', 'contest_date', 'difficulty']
LLAMA = ('unsloth/Llama-3.1-8B-Instruct', '4699cc75b550f9c6f3173fb80f4703b62d946aa5',
         ['tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'config.json'])


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''): h.update(c)
    return h.hexdigest()


def get(repo, rev, name, dest):
    if dest.exists(): return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + '.part')
    with requests.get(f'{HF}/{repo}/resolve/{rev}/{name}', headers=H, stream=True, timeout=120) as r:
        r.raise_for_status()
        with tmp.open('wb') as f:
            for c in r.iter_content(8 << 20): f.write(c)
    tmp.replace(dest)


def main():
    receipt = {'src_dir': str(SRC_DIR), 'files': {}}
    for local, (repo, rev, name, want) in FILES.items():
        dest = SRC_DIR / local
        get(repo, rev, name, dest)
        got = sha(dest); assert got == want, (local, got)
        receipt['files'][local] = dict(repo=repo, revision=rev, file=name, sha256=got, path=str(dest))
        print('ok', local, flush=True)
    repo, rev, parts = LCB
    out = HERE / 'sources/lcb_light.jsonl'
    out.parent.mkdir(exist_ok=True)
    if not out.exists():
        lines = []
        for name in sorted(parts):  # historical order: sorted(glob('test*.jsonl'))
            want, n = parts[name]
            h, buf, count = hashlib.sha256(), b'', 0
            with requests.get(f'{HF}/{repo}/resolve/{rev}/{name}', headers=H, stream=True, timeout=300) as r:
                r.raise_for_status()
                for c in r.iter_content(8 << 20):
                    h.update(c); buf += c
                    *full, buf = buf.split(b'\n')
                    for line in full:
                        if line.strip():
                            row = json.loads(line); count += 1
                            lines.append(json.dumps(dict({k: row.get(k) for k in LCB_KEEP}, source_file=name)))
                if buf.strip():
                    row = json.loads(buf); count += 1
                    lines.append(json.dumps(dict({k: row.get(k) for k in LCB_KEEP}, source_file=name)))
            assert h.hexdigest() == want and count == n, (name, h.hexdigest(), count)
            receipt['files'][f'lcb/{name}'] = dict(repo=repo, revision=rev, file=name, sha256=want, records=n)
            print('ok lcb', name, count, flush=True)
        out.write_text('\n'.join(lines) + '\n')
    else:  # built elsewhere (Turing login node); carry over that host's full-file hash verification
        prior = json.loads((HERE / 'sources/lcb_receipt.json').read_text())
        receipt['files'].update({k: v for k, v in prior['files'].items() if k.startswith('lcb/')})
        receipt['lcb_light_built_on'] = prior.get('host', 'turing.iiit.ac.in')
        assert prior['lcb_light']['sha256'] == sha(out), 'lcb_light.jsonl differs from the verified build'
    receipt['lcb_light'] = dict(path=str(out.relative_to(HERE)), sha256=sha(out))
    repo, rev, names = LLAMA
    tdir = HERE / 'sources/llama_tokenizer'
    for name in names:
        get(repo, rev, name, tdir / name)
    receipt['llama_tokenizer'] = dict(repo=repo, revision=rev, files={n: sha(tdir / n) for n in names})
    (HERE / 'sources/receipt.json').write_text(json.dumps(receipt, indent=1) + '\n')
    print('DONE')


if __name__ == '__main__':
    main()
