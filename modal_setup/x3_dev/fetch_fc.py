#!/usr/bin/env python3
"""Fetch ONLY the header + fc.weight byte range of each released X3 export from Turing node08 scratch (read-only: ssh dd
to stdout), plus the remote sha256 of that range. Every other tensor of an X3 export equals the released EAGLE-3 file,
so the container recreates the export by splicing these bytes into the gate-export template (same header/layout) and
checks the full-file sha256 against the eval release's export_sha256.
  python modal_setup/x3_dev/fetch_fc.py [--jobs 4]          (skips cells already fetched and verified)
Output: modal_setup/x3_dev/inputs/fc/<aid>__<d>.{hdr,fc} + .json (offsets, sha256 local/remote)."""
import concurrent.futures as cf, hashlib, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PKG = REPO / 'rebuttal/runs/x3_eagle_lr_20261109'
S = '/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/x3_eagle_lr_20261109'
HOST = 'yashas.kotre@turing.iiit.ac.in'
OUT = HERE / 'inputs/fc'
TEMPLATE = HERE / 'inputs/gate/maps_lr1e-3/math/export/model.safetensors'


def layout():
    import struct
    with open(TEMPLATE, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n))
    a, b = h['fc.weight']['data_offsets']
    return 8 + n, 8 + n + a, b - a


def ssh(cmd):
    return subprocess.run(['ssh', '-o', 'ConnectTimeout=30', HOST, cmd], capture_output=True, check=True).stdout


def fetch(aid, d):
    base = OUT / f'{aid}__{d}'
    meta = base.with_suffix('.json')
    if meta.is_file() and json.loads(meta.read_text()).get('ok'):
        return aid, d, 'cached'
    hlen, off, n = layout()
    src = f'{S}/fit/{aid}/runs/{d}/export/model.safetensors'
    hdr = ssh(f'head -c {hlen} {src}')
    fc = ssh(f'dd if={src} iflag=skip_bytes,count_bytes skip={off} count={n} bs=4M status=none')
    remote = ssh(f'dd if={src} iflag=skip_bytes,count_bytes skip={off} count={n} bs=4M status=none | sha256sum').split()[0].decode()
    size = int(ssh(f'stat -c %s {src}').strip())
    local = hashlib.sha256(fc).hexdigest()
    tpl_hdr = TEMPLATE.read_bytes()[:hlen]
    ok = len(fc) == n and local == remote and hdr == tpl_hdr and size == TEMPLATE.stat().st_size
    base.with_suffix('.hdr').write_bytes(hdr); base.with_suffix('.fc').write_bytes(fc)
    meta.write_text(json.dumps(dict(aid=aid, d=d, src=src, header_len=hlen, fc_offset=off, fc_nbytes=n, remote_size=size,
                                    fc_sha256_local=local, fc_sha256_remote=remote, header_equals_template=hdr == tpl_hdr,
                                    ok=ok), indent=1))
    return aid, d, 'ok' if ok else 'MISMATCH'


def released():
    out = []
    for p in sorted(PKG.glob('validation/eval_*_release.json')):
        r = json.loads(p.read_text())
        if r.get('passed') and r.get('manual_audit'):
            aid, d = p.name[len('eval_'):-len('_release.json')].rsplit('_', 1)
            out.append((aid, d))
    return out


if __name__ == '__main__':
    jobs = int(sys.argv[sys.argv.index('--jobs') + 1]) if '--jobs' in sys.argv else 4
    OUT.mkdir(parents=True, exist_ok=True)
    cells = released()
    if '--domain' in sys.argv:
        cells = [c for c in cells if c[1] == sys.argv[sys.argv.index('--domain') + 1]]
    print(len(cells), 'released cells', flush=True)
    with cf.ThreadPoolExecutor(jobs) as ex:
        for r in ex.map(lambda c: fetch(*c), cells):
            print(*r, flush=True)
