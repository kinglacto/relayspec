#!/usr/bin/env python3
"""E2a Amendment A2: matched-harness runs that e2a_eval_matched.py cannot express unchanged.

Same as e2a_eval_matched.main() (identical harness loading and identical rebinding of HERE/BASE, checkpoint and guard,
using that module's own HARNESS, B and policy_guard), plus at most one of:
  --root rep/p<r>   HERE/BASE -> <package>/rep/p<r>/matched instead of <package>/matched. Used to re-run a contract
                    whose output already exists (T1 native pass 0, which the T1 harness refuses to repeat under another
                    timing pass; T4 CodeAlpaca native session reference). The root holds byte-identical copies of
                    matched/data/frozen/<domain>_{confirmation,warmup}.json and of the pass-0 release (audit_3pass.py
                    --stage release), so the contract and key are identical to the original run.
  --parent-key K    T1 harness only: AUDITED_ORIGINAL_MAPPED_CONTRACT -> {domain: K}. For checkpoint seed 20260922 the
                    harness pins mapped timing passes > 0 to the paper's original-prompt pass-0 contract; on the fresh
                    cohort the parent is the fresh pass-0 contract K of the same checkpoint (as it already is for seeds
                    20260923/24, where the harness uses the recomputed pass-0 key). The release required is K's.
The harness files are not modified. Usage: e2a3_eval_matched.py [--root R] [--parent-key K] --harness ... <harness args>
"""
import importlib.util
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import e2a_eval_matched as W  # noqa: E402


def _pop(flag):
    if flag not in sys.argv:
        return None
    i = sys.argv.index(flag); v = sys.argv[i + 1]; del sys.argv[i:i + 2]
    return v


def main():
    root = _pop('--root'); parent = _pop('--parent-key')
    assert not (root and parent), 'A2 uses --root and --parent-key separately'
    matched = W.MATCHED if root is None else PKG / root / 'matched'
    assert matched.is_dir(), matched
    i = sys.argv.index('--harness'); name = sys.argv[i + 1]; del sys.argv[i:i + 2]
    spec = importlib.util.spec_from_file_location(f'matched_harness_{name}', W.HARNESS[name])
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.HERE = matched
    if hasattr(mod, 'BASE'):
        mod.BASE = matched
    B = W.B
    if name == 't1':
        mod.checkpoint = lambda domain, seed: B / f'paper_expansion_20260919/fits/T1_subsetmatched_{domain}_{seed}_fivew/export/overrides.safetensors'
    elif name == 't2t4':
        mod.checkpoint = lambda pair, domain: B / f'dflash_matched_domain_t2_t4_20260923/fits/{pair}_subsetmatched_{domain}_20260922_fivew/export/overrides.safetensors'
    else:
        mod.checkpoint = lambda pair, domain, seed: B / f'dflash_matched_domain_seed_extension_t2_t4_20260924/fits/{pair}_subsetmatched_{domain}_{seed}_fivew/export/overrides.safetensors'
    if parent is not None:
        assert name == 't1' and len(parent) == 64
        d = sys.argv[sys.argv.index('--domain') + 1]
        mod.AUDITED_ORIGINAL_MAPPED_CONTRACT = {d: parent}
    mod.guard = W.policy_guard
    W.policy_guard('--preflight' in sys.argv)
    print('E2A3 MATCHED', name, 'root', matched.relative_to(PKG), 'parent', parent, flush=True)
    mod.main()


if __name__ == '__main__':
    main()
