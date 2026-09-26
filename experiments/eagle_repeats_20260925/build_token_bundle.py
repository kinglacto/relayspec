#!/usr/bin/env python3
"""Recover the exact token IDs of the E2 seed-43/44 records that E2 *reused* from the
original 4B LoRA training cohort, and verify them. Local, CPU only, read-only on Turing.

Why: E2 manifests point reused records at
  /tmp/yashas.kotre/spec_decode/experiments/dflash_decay32_20260912/features/<d>/<NNNNN>.pt
which no longer exist on node08/node09 (directory empty; checked 2026-09-25). EAGLE capture
needs the token IDs. The same original cohort survives as:
  math      node12 dflash_auf512_20260912/features/math/<NNNNN>.pt  (source: dflash_lora_pilot rollouts)
  kicad     node12 dflash_auf512_20260912/features/kicad/<NNNNN>.pt
  nanocoder local repo experiments/dflash_nanocoder_20260909/rollouts/full/<NNNNN>.json
Only the first ZIP member (data.pkl, the row metadata) of each .pt is streamed with
`ssh cat | head -c`; tensors are never read. Every recovered record must match:
  * E2 manifest id, prompt_hash (=sha256(json.dumps(prompt_ids))), length, length_available;
  * sha256(str(full_ids)) == token_hash stored for the same (source file, row) by the historical
    EAGLE paired capture (phase1_extensions_20260916/eagle/paired: node07 math/nanocoder, node09 kicad).
Output: tokens/<domain>_reused.json.gz + audit/token_bundle_audit.json. Refuses on any mismatch.
"""
import gzip, hashlib, io, json, os, pickle, struct, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOST = 'yashas.kotre@turing.iiit.ac.in'
MAN = {'math': 'node08', 'nanocoder': 'node08', 'kicad': 'node09'}
PAIRED = {'math': 'node07', 'nanocoder': 'node07', 'kicad': 'node09'}
N12 = '/scratch/node12/yashas.kotre/spec_decode/experiments'
SOURCE = {'math': f'{N12}/dflash_auf512_20260912/features/math',
          'kicad': f'{N12}/dflash_auf512_20260912/features/kicad',
          'nanocoder': str(ROOT / 'experiments/dflash_nanocoder_20260909/rollouts/full')}


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


class _Stub:
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return None


class _Rows(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.startswith('torch'):
            return _Stub()
        return super().find_class(mod, name)

    def persistent_load(self, pid):
        return None


def remote_head(path, n):
    p = subprocess.run(f"ssh -o BatchMode=yes {HOST} 'cat {path}' 2>/dev/null | head -c {n}",
                       shell=True, capture_output=True, check=False)
    return p.stdout


def pt_metadata(path):
    """Unpickle only data.pkl (first member of a torch zip); tensors become None."""
    for n in (4 << 20, 32 << 20, 256 << 20):
        buf = remote_head(path, n)
        assert buf[:4] == b'PK\x03\x04', (path, buf[:8])
        nlen, xlen = struct.unpack('<HH', buf[26:30])
        try:
            return _Rows(io.BytesIO(buf[30 + nlen + xlen:])).load()
        except (EOFError, pickle.UnpicklingError):
            continue
    raise RuntimeError('data.pkl larger than 256 MiB or unreadable: ' + path)


def remote_json(path):
    out = subprocess.run(['ssh', '-o', 'BatchMode=yes', HOST, f'cat {path}'], capture_output=True, check=True)
    return json.loads(out.stdout)


def main():
    audit = {'hosts': {}, 'domains': {}}
    for d in ('math', 'nanocoder', 'kicad'):
        base = f'/scratch/{MAN[d]}/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/manifests'
        need = {}
        man_sha = {}
        for seed in (43, 44):
            raw = subprocess.run(['ssh', '-o', 'BatchMode=yes', HOST, f'cat {base}/4b_{d}_subset{seed}.json'],
                                 capture_output=True, check=True).stdout
            man_sha[seed] = hashlib.sha256(raw).hexdigest()
            m = json.loads(raw)
            assert m['contract'] == digest({k: v for k, v in m.items() if k != 'contract'})
            for it in m['items']:
                if 'dflash_decay32_20260912/features' in it['path']:
                    prev = need.setdefault(it['id'], it)
                    assert prev['path'] == it['path'] and prev['row'] == it['row']
        files = sorted({Path(it['path']).name for it in need.values()})
        # Historical EAGLE paired capture: (source file name, row) -> token_hash
        pdir = f'/scratch/{PAIRED[d]}/yashas.kotre/spec_decode/experiments/phase1_extensions_20260916/eagle/paired/{d}'
        with ThreadPoolExecutor(8) as ex:
            paired = list(ex.map(pt_metadata, [f'{pdir}/{i:05d}.pt' for i in range(128)]))
        hashes = {}
        for shard in paired:
            for r in shard['rows']:
                key = (Path(r['source']).name, r['source_row'])
                assert Path(r['source']).parent.name == d and key not in hashes
                hashes[key] = (r['token_hash'], r['group_id'], r['prompt_length'], len(r['positions']))
        assert len(hashes) == 4096, len(hashes)
        # Original rows
        if d == 'nanocoder':
            src = {f: json.loads((Path(SOURCE[d]) / f.replace('.pt', '.json')).read_text())['rows'] for f in files}
        else:
            with ThreadPoolExecutor(8) as ex:
                got = list(ex.map(lambda f: pt_metadata(f'{SOURCE[d]}/{f}'), files))
            src = {f: g['rows'] for f, g in zip(files, got)}
        out, errors = {}, []
        for rid, it in need.items():
            f = Path(it['path']).name
            r = src[f][it['row']]
            p, full = r['prompt_token_ids'], r['full_ids']
            th, gid, plen, npos = hashes[(f, it['row'])]
            checks = dict(id=r['group_id'] == rid == gid, prompt_hash=digest(p) == it['prompt_hash'],
                          length=min(len(full), len(p) + 4096) == it['length'],
                          length_available=len(full) - len(p) == it.get('length_available', len(full) - len(p)),
                          prefix=full[:len(p)] == p, token_hash=hashlib.sha256(str(full).encode()).hexdigest() == th,
                          paired_shape=(plen, npos) == (len(p), len(full)))
            if not all(checks.values()):
                errors.append(dict(id=rid, file=f, row=it['row'], checks=checks))
                continue
            out[rid] = dict(group_id=rid, prompt_token_ids=p, output_ids=full[len(p):], full_ids=full,
                            original_file=f, original_row=it['row'])
        audit['domains'][d] = dict(manifest_sha256=man_sha, reused_unique=len(need), recovered=len(out),
                                   errors=errors[:20], error_count=len(errors), source=SOURCE[d],
                                   paired_token_hash_source=pdir, original_files=len(files),
                                   truncated_to_cap=sum(len(v['full_ids']) != need[k]['length'] for k, v in out.items()))
        print(d, audit['domains'][d]['reused_unique'], 'reused;', len(errors), 'errors', flush=True)
        if errors:
            continue
        dest = HERE / 'tokens' / f'{d}_reused.json.gz'
        with gzip.open(dest, 'wt') as fh:
            json.dump(out, fh)
        audit['domains'][d]['bundle_sha256'] = hashlib.sha256(dest.read_bytes()).hexdigest()
    audit['passed'] = all(v['error_count'] == 0 and v['recovered'] == v['reused_unique'] for v in audit['domains'].values())
    (HERE / 'audit' / 'token_bundle_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print('PASSED' if audit['passed'] else 'FAILED')
    sys.exit(0 if audit['passed'] else 1)


if __name__ == '__main__':
    main()
