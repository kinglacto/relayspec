#!/usr/bin/env python3
"""W2E matched: the paper's T2/T4 matched harness (sha pinned by E3), unmodified, on the ORIGINAL CodeAlpaca prompts
(byte-identical copies in matched/data/frozen, checked), for the E3b mixed checkpoint (mapped) and the native drafter.
  w2e_eval_matched.py --pair T2 --domain codealpaca --method {mapped,native} --timing-pass R"""
import importlib.util, sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import w2e_common as W  # noqa: E402


def main():
    a = sys.argv
    method = a[a.index('--method') + 1]
    assert a[a.index('--pair') + 1] == 'T2' and a[a.index('--domain') + 1] == 'codealpaca' and method in ('mapped', 'native')
    W.E3.verify_pins()
    if W.E3.sha(W.E3.MATCHED_HARNESS) != W.E3.MATCHED_HARNESS_SHA256:
        raise RuntimeError('matched harness differs from the paper')
    for n in ('codealpaca_confirmation.json', 'codealpaca_warmup.json'):
        if W.E3.sha(PKG / 'matched/data/frozen' / n) != W.E3.MATCHED_COPY_SHA256[n]:
            raise RuntimeError(f'{n} is not the paper file')
    ck = W.ROOT / W.CKPT if method == 'mapped' else None
    W.check_checkpoint(ck)
    spec = importlib.util.spec_from_file_location('matched_harness_t2t4', W.E3.MATCHED_HARNESS)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.HERE = PKG / 'matched'; mod.BASE = PKG / 'matched'
    mod.checkpoint = lambda pair, domain: ck
    mod.guard = lambda preflight: W.guard()
    mod.require_release = lambda path, key: None
    mod.main()


if __name__ == '__main__':
    main()
