"""E2a 3-pass Modal campaign (2026-11-09): shared Modal gates for the canonical and matched-harness wrappers.

User-approved (2026-11-09): a Modal allocation is recorded as SLURM_JOB_ID=modal-<MODAL_TASK_ID>.

allocation_guard()  SLURM_JOB_ID must equal 'modal-' + MODAL_TASK_ID (set by the container driver).
release_gate(...)   replaces the per-key manual release (the Turing release files are keyed by Turing contracts, whose
                    artifact pins include Turing-only staging receipts). The run's contract is diffed against the
                    Turing E2a contract of the SAME run tag (pass 0, node08 L40S; ref/ref_contracts.json, extracted
                    from the Turing per-run JSONs). Allowed differences only:
                      - artifact_sha256 entries for staging receipts (Turing download_manifest.json vs Modal
                        modal_stage_receipt.json); every weight/config/tokenizer hash must be equal;
                      - timing_pass (must equal E2A3_PASS) and, for the T1 matched harness's own mapped repetitions,
                        validated_parent_contract (added by that harness for passes > 0);
                      - canonical only: one added code key (the Modal wrapper's own sha256).
                    Everything else (case, prompt file sha, warmup sha, checkpoint sha, cap, seed, sampler, timer,
                    versions, all canonical/E2a/harness code hashes) must be equal. Writes
                    $E2A3_OUT/modal_gate/<key>.json and refuses the run otherwise.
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


def release_gate(contract, key, allowed_top=(), extra_code_key=None, actual_pass=None):
    """actual_pass: the harness's parsed --timing-pass (matched harnesses; the T2/T4 harness keeps the pass out of its
    contract and writes it to pass{N}.json, the T1 harness adds it to the contract only when > 0)."""
    tag = os.environ['E2A3_TAG']
    want_pass = int(os.environ['E2A3_PASS'])
    ref = json.loads((HERE / 'ref/ref_contracts.json').read_text())[tag]
    problems = []
    if digest(contract) != key:
        problems.append('contract/key mismatch')
    got_pass = contract['timing_pass'] if 'timing_pass' in contract else (actual_pass if actual_pass is not None else 0)
    if got_pass != want_pass or (actual_pass is not None and actual_pass != want_pass):
        problems.append(f'timing_pass {got_pass} (argv {actual_pass}) != expected {want_pass}')
    art_a = {k: v for k, v in contract['artifact_sha256'].items() if Path(k).name not in STAGING_RECEIPTS}
    art_b = {k: v for k, v in ref['artifact_sha256'].items() if Path(k).name not in STAGING_RECEIPTS}
    if art_a != art_b:
        problems.append(f'artifact hashes differ: {diff(art_a, art_b)}')
    skip = {'artifact_sha256', 'timing_pass', *allowed_top}
    if extra_code_key is not None:
        code = dict(contract['code'])
        if code.pop(extra_code_key, None) is None:
            problems.append('wrapper code key missing')
        if code != ref['code']:
            problems.append(f"code hashes differ: {diff(code, ref['code'])}")
        skip.add('code')
    other = diff({k: v for k, v in contract.items() if k not in skip}, {k: v for k, v in ref.items() if k not in skip})
    if other:
        problems.append(f'contract fields differ: {other}')
    receipt = dict(key=key, tag=tag, expected_pass=want_pass, reference_key=digest(ref),
                   reference='Turing E2a contract of the same run tag, pass 0 (node08 L40S)',
                   full_diff_vs_reference=diff(contract, ref), passed=not problems, problems=problems,
                   slurm_job_id=os.environ.get('SLURM_JOB_ID'), modal_task_id=os.environ.get('MODAL_TASK_ID'))
    out = Path(os.environ['E2A3_OUT']) / 'modal_gate' / f'{key}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1) + '\n')
    print('MODAL GATE', json.dumps({k: receipt[k] for k in ('tag', 'key', 'passed', 'problems')}), flush=True)
    if problems:
        raise RuntimeError(f'Modal gate refused {tag}: {problems}')
