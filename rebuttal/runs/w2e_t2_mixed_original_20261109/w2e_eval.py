#!/usr/bin/env python3
"""W2E canonical: the UNCHANGED canonical evaluator on the ORIGINAL T2 MATH / GSM8K prompts (configs/T2.json), for the
E3b mixed checkpoint (mapped) and the native Qwen3-4B DFlash drafter. As w2c_eval.py / e3_eval.py; the per-key release
is replaced by the W2E gate (policy flag + checkpoint sha256).
  w2e_eval.py --pair T2 --task {math,gsm} --method {mapped,native} [--checkpoint <E3b export>] --temperature 0 --timing-pass R"""
import sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import w2e_common as W  # noqa: E402
sys.path.insert(0, str(W.E3.EXPANSION))
import evaluate as canonical  # noqa: E402
_hashes = canonical.source_hashes


def main():
    a = sys.argv
    v = lambda f: a[a.index(f) + 1] if f in a else None
    assert v('--pair') == 'T2' and v('--task') in ('math', 'gsm') and v('--temperature') in ('0', '0.0') and v('--method') in ('mapped', 'native')
    ck = v('--checkpoint')
    assert (ck == W.CKPT) if v('--method') == 'mapped' else ck is None
    W.check_checkpoint(W.ROOT / ck if ck else None)
    W.E3.verify_pins()
    canonical.HERE = PKG
    canonical.execution_guard = lambda preflight=False: W.guard()
    canonical.require_release = lambda path, key: None
    canonical.source_hashes = lambda: dict(_hashes(), **{f'w2e/{n}': W.E3.sha(PKG / n) for n in ('w2e_eval.py', 'w2e_common.py')})
    canonical.main()


if __name__ == '__main__':
    main()
