#!/usr/bin/env python3
"""W2C matched: the paper's T4 matched harness (dflash_matched_domain_t2_t4_20260923/evaluate_matched.py, sha pinned by
E3), unmodified, on the ORIGINAL Table 3 Chat prompts (byte-identical copies in matched/data/frozen, checked), for the two
T4 NuminaMath fits (mapped) and the native drafter. As e3_eval_matched.py, with checkpoint -> the NuminaMath fit given by
--numina {43,44}, and the per-key release replaced by the W2C gate.
  w2c_eval_matched.py --pair T4 --domain chat --method {mapped,native} --timing-pass 0 [--numina 43|44]"""
import importlib.util, sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import w2c_common as W  # noqa: E402


def main():
    a = sys.argv
    sub = None
    if '--numina' in a:
        i = a.index('--numina'); sub = int(a[i + 1]); del a[i:i + 2]
    method = a[a.index('--method') + 1]
    assert a[a.index('--pair') + 1] == 'T4' and a[a.index('--domain') + 1] == 'chat' and (sub in W.NUMINA_FITS) == (method == 'mapped')
    W.E3.verify_pins()
    if W.E3.sha(W.E3.MATCHED_HARNESS) != W.E3.MATCHED_HARNESS_SHA256:
        raise RuntimeError('matched harness differs from the paper')
    for n in ('chat_confirmation.json', 'chat_warmup.json'):
        if W.E3.sha(PKG / 'matched/data/frozen' / n) != W.E3.MATCHED_COPY_SHA256[n]:
            raise RuntimeError(f'{n} is not the paper file')
    ck = Path(W.NUMINA_FITS[sub]) if sub else None
    W.check_checkpoint(ck)
    spec = importlib.util.spec_from_file_location('matched_harness_t2t4', W.E3.MATCHED_HARNESS)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.HERE = PKG / 'matched'; mod.BASE = PKG / 'matched'
    mod.checkpoint = lambda pair, domain: ck
    mod.guard = lambda preflight: W.guard()
    mod.require_release = lambda path, key: None              # W2C gate: policy flag + checkpoint sha256 (above)
    mod.main()


if __name__ == '__main__':
    main()
