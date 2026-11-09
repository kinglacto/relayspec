#!/usr/bin/env python3
"""E2a Amendment A2 (3 timing passes): shared definitions for audit_3pass.py, make_jobs_3pass.py and aggregate_3pass.py.

Cells (the six used in the rebuttal): T1 codealpaca (matched t1), T1 code, T4 math, T4 gsm, T4 code (canonical),
T4 codealpaca (matched t2t4 / seedext). Chat cells are not part of A2 (not reported in the rebuttal).
Per cell and new pass r in {1, 2} one Slurm job runs, on one GPU, sequentially:
  r = 1: mapped checkpoints (checkpoint order), then the native run
  r = 2: the native run, then mapped checkpoints (checkpoint order)
Native run kinds:
  'native_rep' (T1 codealpaca, counts as native pass r): the T1 harness refuses native timing passes > 0, so its
               pass-0 contract is re-run unchanged into a separate root rep/p<r>/matched (byte-identical frozen data
               and release copies). Key = native pass-0 key.
  'native_ref' (all other cells, diagnostic only, NOT in x native): the native pass-r contract (already measured
               2026-11-06/07) re-run unchanged into rep/p<r>/ so the new mapped passes have a same-session native.
Pure definitions; importing this module runs nothing.
"""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = 'rebuttal/runs/e2a_fresh_transfer_20261106'
CELLS = [('T1', 'codealpaca'), ('T1', 'code'), ('T4', 'math'), ('T4', 'gsm'), ('T4', 'code'), ('T4', 'codealpaca')]
NEW_PASSES = (1, 2)
FLAG = 'e2a3_authorized'
# Amendment A3 (2026-11-10): the two Chat -> Chat cells, now reported in the rebuttal. Selected with E2A3_SET=chat; every
# A3 file carries the suffix SFX so no A2 file is touched. Same design, harnesses and run order as A2.
SET = os.environ.get('E2A3_SET', 'a2')
assert SET in ('a2', 'chat'), SET
SFX = ''
if SET == 'chat':
    CELLS = [('T1', 'chat'), ('T4', 'chat')]
    FLAG = 'e2a3_chat_authorized'
    SFX = '_chat'

# Measured pass-0 Slurm elapsed minutes per run (sacct, jobs 58404-58441, node08, 2026-11-06/07).
PASS0_MIN = {
    'T1_codealpaca_mapped': 5.1, 'T1_codealpaca_native': 5.0,
    'T1_code_mapped': 11.7, 'T1_code_native': 11.3,
    'T4_math_mapped': 12.6, 'T4_math_native': 11.7,
    'T4_gsm_mapped': 5.3, 'T4_gsm_native': 3.8,
    'T4_code_mapped': 8.6, 'T4_code_native': 8.6,
    'T4_codealpaca_mapped': 7.1, 'T4_codealpaca_native': 5.6,
    # A3 (sacct, e2a pass-0 chat jobs): T1 chat mapped/native ~31/29 min; T4 chat native 13 min, mapped taken as 15.
    'T1_chat_mapped': 31.0, 'T1_chat_native': 29.2,
    'T4_chat_mapped': 15.0, 'T4_chat_native': 13.1,
}


def read(p):
    return json.loads(Path(p).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def plan_entries():
    return read(HERE / 'plan.json')


def cell_entries(pair, cohort):
    out = [p for p in plan_entries() if p['pair'] == pair and p['cohort'] == cohort]
    assert len(out) in (3, 4) and sum(p['method'] == 'native' for p in out) == 1, (pair, cohort)
    return out


def with_pass(args, r):
    a = list(args)
    i = a.index('--timing-pass')
    a[i + 1] = str(r)
    return a


def native_kind(pair, cohort):
    nat = next(p for p in cell_entries(pair, cohort) if p['method'] == 'native')
    return 'native_rep' if nat['passes'] == [0] else 'native_ref'


def guard():
    """Job-level gate (as L1 A4): the A2 flag must be true and the job must hold a Slurm allocation."""
    policy = read(HERE / 'execution_policy.json')
    if not policy.get(FLAG, False):
        raise SystemExit(f'{FLAG} is false in execution_policy.json; {SET} not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise SystemExit('A2 runs require a recorded Slurm allocation')
    print('E2A3 GUARD OK', os.environ['SLURM_JOB_ID'], flush=True)
