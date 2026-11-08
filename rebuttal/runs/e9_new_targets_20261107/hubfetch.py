"""Read-only Hugging Face Hub access for the local selection/preparation scripts.

huggingface.co (API, small git-stored files) is reachable from the laptop; the large-file CDN (us.aws.cdn.hf.co, the
target of LFS/Xet redirects) is not. Large files and byte ranges are therefore streamed through the Turing login node
as `ssh ... curl -sfL <url>` to STDOUT: nothing is written on Turing (read-only use, README section 9). Every
downloaded file is SHA-256-checked against the Hub's LFS object id (X-Linked-Etag / tree API) by the caller.
"""
import json
import subprocess
import time

API = 'https://huggingface.co'
TURING = 'yashas.kotre@turing.iiit.ac.in'
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']


def get_json(url, retries=4):
    import requests
    for k in range(retries):
        try:
            r = requests.get(url, timeout=(15, 60))
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            if k == retries - 1:
                raise
            print('retry', url, e, flush=True); time.sleep(5 * (k + 1))


def get_bytes(url, start=None, end=None, timeout=110):
    """Bytes of url (optionally the inclusive byte range [start, end]) via the Turing login node, stdout only."""
    rng = f" -r {start}-{end}" if start is not None else ''
    cmd = SSH + [TURING, f"timeout {timeout - 10} curl -sfL{rng} '{url}'"]
    for k in range(3):
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
        if r.returncode == 0:
            return r.stdout
        time.sleep(5 * (k + 1))
    raise RuntimeError(f'fetch failed: {url} rc={r.returncode} {r.stderr[-300:]!r}')


def lfs_sha256(repo, rev, path, repo_type='model'):
    """LFS object id (= SHA-256 of the file) from the Hub tree API; None for git-stored files."""
    for e in tree(repo, rev, repo_type) or []:
        if e.get('path') == path:
            return (e.get('lfs') or {}).get('oid'), e.get('size'), e.get('oid')
    raise KeyError(f'{repo}@{rev}:{path} not in tree')


def tree(repo, rev, repo_type='model'):
    kind = 'datasets' if repo_type == 'dataset' else 'models'
    return get_json(f'{API}/api/{kind}/{repo}/tree/{rev}?recursive=true')


def safetensors_header(repo, sha):
    import struct
    url = f'{API}/{repo}/resolve/{sha}/adapter_model.safetensors'
    n = struct.unpack('<Q', get_bytes(url, 0, 7))[0]
    assert n < 50_000_000
    return json.loads(get_bytes(url, 8, 8 + n - 1))
