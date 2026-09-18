import sys
from pathlib import Path
for node,pairs in [('node08',['T2']),('node09',['T3','T4'])]:
 root=Path('/scratch')/node/'yashas.kotre/spec_decode/experiments/dflash_phase2_optimized_20260915'
 sys.path.insert(0,str(root))
 import contract as c
 for pair in pairs:
  # Import resolves the node08 module; node09 audited artifact paths are explicit.
  a=root/'artifacts'/pair/'validation/launch_audit.json';d=c.read(a);assert d['passed']
  c.put(a.with_name('release.json'),dict(passed=True,manual_audit=True,fingerprint=d['fingerprint'],timing_wrapper_sha=c.sha(root/'inference/full_retry.py'),token_equality_gate='Waived explicitly by user 2026-09-15; disagreement counts retained; throughput evaluation only',audit_sha=c.sha(a),review='Reviewed completion, input alignment, cap/finish behavior, L40S memory and 32768 resolved budget. Compilation-contaminated timings excluded by wrapper.'))
