#!/usr/bin/env python3
"""W2F: timing passes 1 and 2 for the five T4 single-domain Spec-Bench arms of E3's Spec-Bench package
(mapped_numina_subset43/44, mapped_chat_s20260922/23/24), which pre-registered pass 0 only. Runs E3's specbench_eval.py
module UNCHANGED (its canonical rebinds, shard handling, node/pin checks, guard and lock) with these in-process changes:
  * plan.json as read by check_argv: passes [0, 1, 2] for exactly these five arms (nothing else changes);
  * canonical.HERE -> this package (outputs evaluations/<key>/part0.json; E3's outputs are not touched);
  * canonical.require_release -> W2F gate: policy flag + the checkpoint sha256 equals common_sb.REFERENCE_FITS;
  * source_hashes -> E3's + this wrapper.
  w2f_eval.py --shard K --pair T4 --task chat --method mapped --temperature 0 --timing-pass {1,2} --checkpoint <ref fit>"""
import json, os, sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
SB = ROOT / 'rebuttal/runs/e3_t4_mixed_20261107/specbench'
sys.path.insert(0, str(SB))
sys.dont_write_bytecode = True
import specbench_eval as S  # noqa: E402
ARMS = ('mapped_numina_subset43', 'mapped_numina_subset44', 'mapped_chat_s20260922', 'mapped_chat_s20260923', 'mapped_chat_s20260924')


def main():
    pol = json.loads((PKG / 'execution_policy.json').read_text())
    if pol.get('w2f_eval_authorized') is not True or not os.environ.get('SLURM_JOB_ID'):
        raise SystemExit('w2f_eval_authorized is false or no Slurm allocation')
    a = sys.argv
    tp = int(a[a.index('--timing-pass') + 1])
    assert tp in (1, 2), 'W2F runs timing passes 1 and 2 only'
    S.SHARD = S._pop_shard(sys.argv)
    orig_read = S.sb.read

    def read(p):
        v = orig_read(p)
        if str(p).endswith('plan.json'):
            for arm in v:
                if arm.get('arm') in ARMS:
                    arm['passes'] = [0, 1, 2]
        return v
    S.sb.read = read
    S.ARM = S.check_argv(sys.argv)
    assert S.ARM['arm'] in ARMS, S.ARM['arm']
    ref = S.sb.REFERENCE_FITS[S.ARM['arm']]
    ck = Path(a[a.index('--checkpoint') + 1])
    assert S.sb.sha(ck) == ref[2], 'checkpoint sha256 differs from REFERENCE_FITS'
    canon = S.canonical
    canon.HERE = PKG
    canon.require_release = lambda path, key: None
    base_hashes = S.source_hashes
    canon.source_hashes = lambda: dict(base_hashes(), **{'w2f/w2f_eval.py': S.sb.sha(PKG / 'w2f_eval.py')})
    canon.main()


if __name__ == '__main__':
    main()
