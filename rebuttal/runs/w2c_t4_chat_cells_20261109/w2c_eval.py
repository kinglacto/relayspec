#!/usr/bin/env python3
"""W2C canonical: the UNCHANGED canonical evaluator on the ORIGINAL Table 4 T4 Chat prompts (configs/T4.json), for the
three T4 Chat-fit checkpoints (mapped) and the native Llama DFlash drafter. As e3_eval.py, with the checkpoint list of
w2c_common and the per-key release replaced by the W2C gate (policy flag + checkpoint sha256).
  w2c_eval.py --pair T4 --task chat --method {mapped,native} [--checkpoint <chat fit>] --temperature 0 --timing-pass 0"""
import sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import w2c_common as W  # noqa: E402
sys.path.insert(0, str(W.E3.EXPANSION))
import evaluate as canonical  # noqa: E402
_hashes = canonical.source_hashes


def main():
    a = sys.argv
    v = lambda f: a[a.index(f) + 1] if f in a else None
    assert v('--pair') == 'T4' and v('--task') == 'chat' and v('--temperature') in ('0', '0.0') and v('--method') in ('mapped', 'native')
    ck = v('--checkpoint')
    assert (ck in W.CHAT_FITS.values()) if v('--method') == 'mapped' else ck is None
    W.check_checkpoint(ck)
    W.E3.verify_pins()
    canonical.HERE = PKG
    canonical.execution_guard = lambda preflight=False: W.guard()
    canonical.require_release = lambda path, key: None          # W2C gate: policy flag + checkpoint sha256 (above)
    canonical.source_hashes = lambda: dict(_hashes(), **{f'w2c/{n}': W.E3.sha(PKG / n) for n in ('w2c_eval.py', 'w2c_common.py')})
    canonical.main()


if __name__ == '__main__':
    main()
