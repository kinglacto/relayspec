"""T1o extra timing passes on Modal (2026-11-09): Modal gates for t1op_eval.py. Adapted from modal_setup/e2a_3pass/e2a3_gate.py.

User-approved (2026-11-09): "run the 2 extra passes on modal L40s"; a Modal allocation is recorded as
SLURM_JOB_ID=modal-<MODAL_TASK_ID> (same convention as the earlier E2a/E3b/X3 Modal campaigns).

allocation_guard()  SLURM_JOB_ID must equal 'modal-' + MODAL_TASK_ID (set by the container driver).
release_gate(...)   replaces the per-key manual release (Turing releases are keyed by Turing contracts). The run's contract
                    is diffed against the Turing T1o contract of the SAME (arm, task) at timing pass 0 (node08/node09
                    L40S; ref/ref_contracts.json, extracted from the Turing per-run JSONs). Allowed differences only:
                      - artifact_sha256 entries for staging receipts (Turing download_manifest.json vs Modal
                        modal_stage_receipt.json); every weight/config/tokenizer hash must be equal;
                      - timing_pass (must equal T1OP_PASS);
                      - one added code key (this Modal wrapper's own sha256).
                    Everything else (case, prompt file sha, warmup sha, checkpoint sha, cap, seed, sampler, timer, versions,
                    all canonical + t1o code hashes) must be equal. Writes $T1OP_OUT/modal_gate/<key>.json; refuses otherwise.
"""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGING_RECEIPTS = ('download_manifest.json', 'modal_stage_receipt.json')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def diff(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += diff(a.get(k, '<absent>'), b.get(k, '<absent>'), f'{path}.{k}' if path else k)
        return out
    return [] if a == b else [path]


def allocation_guard():
    task = os.environ.get('MODAL_TASK_ID')
    if not task or os.environ.get('SLURM_JOB_ID') != f'modal-{task}':
        raise RuntimeError('Modal gate: SLURM_JOB_ID must be modal-<MODAL_TASK_ID>')


def release_gate(contract, key, extra_code_key):
    tag = os.environ['T1OP_TAG']
    want_pass = int(os.environ['T1OP_PASS'])
    ref = json.loads((HERE / 'ref/ref_contracts.json').read_text())[tag]
    problems = []
    if digest(contract) != key:
        problems.append('contract/key mismatch')
    if contract.get('timing_pass') != want_pass:
        problems.append(f"timing_pass {contract.get('timing_pass')} != expected {want_pass}")
    art_a = {k: v for k, v in contract['artifact_sha256'].items() if Path(k).name not in STAGING_RECEIPTS}
    art_b = {k: v for k, v in ref['artifact_sha256'].items() if Path(k).name not in STAGING_RECEIPTS}
    if art_a != art_b:
        problems.append(f'artifact hashes differ: {diff(art_a, art_b)}')
    code = dict(contract['code'])
    if code.pop(extra_code_key, None) is None:
        problems.append('wrapper code key missing')
    if code != ref['code']:
        problems.append(f"code hashes differ: {diff(code, ref['code'])}")
    skip = {'artifact_sha256', 'timing_pass', 'code'}
    other = diff({k: v for k, v in contract.items() if k not in skip}, {k: v for k, v in ref.items() if k not in skip})
    if other:
        problems.append(f'contract fields differ: {other}')
    receipt = dict(key=key, tag=tag, expected_pass=want_pass, reference_key=digest(ref),
                   reference='Turing T1o contract of the same (arm, task), timing pass 0 (L40S)',
                   full_diff_vs_reference=diff(contract, ref), passed=not problems, problems=problems,
                   slurm_job_id=os.environ.get('SLURM_JOB_ID'), modal_task_id=os.environ.get('MODAL_TASK_ID'))
    out = Path(os.environ['T1OP_OUT']) / 'modal_gate' / f'{key}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1) + '\n')
    print('MODAL GATE', json.dumps({k: receipt[k] for k in ('tag', 'key', 'passed', 'problems')}), flush=True)
    if problems:
        raise RuntimeError(f'Modal gate refused {tag}: {problems}')
