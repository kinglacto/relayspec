#!/usr/bin/env python3
"""Amendment A3 (E7b): relay the shared E7 inputs for T6 from node08 to node09 (CPU job on node09), never overwriting.

Relayed (read-only on node08, over ssh like A2's export relay): pair_collection/T3/math/<released key>/{contract.json,
generation_summary.json, rollouts/, capture_T5/alignment_cache/} (~0.7 GB). Steps: sha256 list built ON node08; tar stream
extracted with --skip-old-files (an existing file is kept and verified, never replaced); `sha256sum -c` of every listed
file on node09. Then checks: generation summary/contract = the released key; 16,384 rollouts; the T5 alignment pin
recomputed on node09 (e7_align.descriptor_t5: tokenizer files of the staged target/source, versions) equals the released
pin; the Qwen3-8B tokenizer files equal Qwen3-4B's. Report: node_reports/e7b/relay_node09.json.
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402

SRC_HOST = 'node08'
ITEMS = ['contract.json', 'generation_summary.json', 'rollouts', 'capture_T5/alignment_cache']


def main():
    E.guard('capture_authorized')
    rel = sorted((HERE / 'validation').glob(f'pair_collection_{E.GEN_PAIR}_{E.DOMAIN}_*_release.json'))
    assert len(rel) == 1
    key = E.read(rel[0])['contract']
    sub = f'{E.REL}/pair_collection/{E.GEN_PAIR}/{E.DOMAIN}/{key}'
    remote, local = f'{E.NODE_ROOT}/{sub}', HERE / 'pair_collection' / E.GEN_PAIR / E.DOMAIN / key
    local.mkdir(parents=True, exist_ok=True)
    report_dir = HERE / 'node_reports/e7b'
    report_dir.mkdir(parents=True, exist_ok=True)
    listing = report_dir / f"relay_sha256_{os.environ['SLURM_JOB_ID']}.txt"
    ssh = ['ssh', '-o', 'BatchMode=yes', SRC_HOST]
    with open(listing, 'w') as f:
        subprocess.run(ssh + [f"cd {remote} && find {' '.join(ITEMS)} -type f -print0 | sort -z | xargs -0 sha256sum"], stdout=f, check=True)
    n = sum(1 for _ in open(listing))
    p1 = subprocess.Popen(ssh + [f"cd {remote} && tar -cf - {' '.join(ITEMS)}"], stdout=subprocess.PIPE)
    subprocess.run(['tar', '-xf', '-', '--skip-old-files', '-C', str(local)], stdin=p1.stdout, check=True)
    p1.stdout.close()
    assert p1.wait() == 0
    chk = subprocess.run(['sha256sum', '--quiet', '-c', str(listing)], cwd=local, capture_output=True, text=True)
    assert chk.returncode == 0, chk.stdout[-2000:] + chk.stderr[-2000:]
    summ = E.read(local / 'generation_summary.json')
    assert summ['complete'] and summ['records'] == E.COUNT and summ['contract'] == key and E.digest(E.read(local / 'contract.json')) == key
    rolls = len(list((local / 'rollouts').glob('*.json')))
    assert rolls == E.COUNT, rolls
    import e7_align
    import e7_collect
    pin = e7_align.t4c.digest(e7_align.descriptor_t5())
    released = E.require_release('T5_alignment_full_release.json', collection_contract=key)['pin']
    assert pin == released, (pin, released)
    memo = len(list((local / 'capture_T5/alignment_cache').glob('*.json.gz')))
    tok = e7_collect.t6_tokenizer_identity()
    E.write(report_dir / 'relay_node09.json', dict(passed=True, key=key, files_relayed_and_verified=n, rollouts=rolls, memo_files=memo, pin=pin,
                                                   released_pin=released, tokenizer_identity=tok, listing=str(listing.relative_to(HERE)),
                                                   listing_sha256=E.sha(listing), host=os.uname().nodename, job_id=os.environ['SLURM_JOB_ID']))
    print('E7B_RELAY_OK', n, 'files', rolls, 'rollouts', memo, 'memo files', 'pin', pin[:12], flush=True)


if __name__ == '__main__':
    main()
