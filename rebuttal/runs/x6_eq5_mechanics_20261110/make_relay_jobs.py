#!/usr/bin/env python3
"""Render node09 dev-evaluation jobs for X6 checkpoints whose fit audit passed (local). node08 scratch is not mounted on
node09, so each job first copies the export from node08 over ssh (an existing allocation there) into the identical node09
path and verifies its sha256 against the fit audit (the evaluator then re-hashes it into its contract, whose key must match
the released key). Usage: make_relay_jobs.py <copy with audit/fits_audit.json> ck1 ck2 ..."""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_x6 as X  # noqa: E402

src = Path(sys.argv[1])
info = X.read(src / 'audit/fits_audit.json')
assert info['passed']
for ck in sys.argv[2:]:
    sha = info['info'][ck]['export_sha256']
    rel = X.checkpoints()[ck]
    t = (PKG / 'jobs' / f'd_{ck}.sbatch').read_text().replace('--nodelist=node08', '--nodelist=node09').replace(f'x6-d_{ck}', f'x6-d_{ck}_n09')
    head, sep, tail = t.partition('export OMP_NUM_THREADS')
    exp = f'{X.NODE_ROOT}/{rel}'
    relay = (f'if [ ! -f {exp} ]; then mkdir -p $(dirname {exp}); ssh -o BatchMode=yes node08 cat {exp} > {exp}.relay; '
             f'echo "{sha}  {exp}.relay" | sha256sum -c - && mv -n {exp}.relay {exp}; fi\n'
             f'echo "{sha}  {exp}" | sha256sum -c -\n')
    (PKG / 'jobs' / f'd_{ck}_n09.sbatch').write_text(head + relay + sep + tail)
    print('rendered', ck, sha[:12])
