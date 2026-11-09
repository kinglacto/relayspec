#!/usr/bin/env python3
"""X3 dev evaluation (EAGLE venv): the Table 13 evaluator chain exactly as L7 runs it (l7_evaluate.outer_source, L7_INNER,
L7_LOAD), plus ONE inner substitution: the 128 test prompts -> the L1 dev file of the same target
  rows=read(source/f'{d}_eval.json') -> rows=read(ROOT/'<L1 dev dir>'/f'{d}_dev.json')
run as --workers 2 --worker 0, i.e. the 64-prompt L1 dev split (rows[0::2]) used for every DFlash learning-rate result.
Greedy, BF16, caps 2,048 / 2,048 / 8,192 (math / NanoCoder / KiCad), tree 60/7/10, warmups unchanged.
  x3_eval.py --arm <aid> --domain d [--gatecheck]    (gatecheck: the 2-update gate export, plumbing check)"""
import os, sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x3_common as X  # noqa: E402
import l7_evaluate as E7  # noqa: E402

DEV_SUB = ("rows=read(source/f'{d}_eval.json')", f"rows=read(ROOT/'{X.L1_DEV_REL}'/f'{{d}}_dev.json')")


def inner(source):
    source = E7.L7_INNER(source)
    assert source.count(DEV_SUB[0]) == 1
    return source.replace(*DEV_SUB)


def link(dest, target):
    try:
        os.symlink(target, dest)
    except FileExistsError:
        assert os.readlink(dest) == str(target), dest


def main():
    argv = sys.argv[1:]
    aid, d = argv[argv.index('--arm') + 1], argv[argv.index('--domain') + 1]
    gatecheck = '--gatecheck' in argv
    assert aid in X.ARMS and d in X.DOMAINS and not (gatecheck and aid not in X.GATE_ARMS)
    X.guard('x3_gate_authorized' if gatecheck else 'x3_eval_dev_authorized')
    X.C7.verify_pins('eval')
    e = X.eval_dir(aid, gatecheck)
    e.mkdir(parents=True, exist_ok=True)
    link(e / 'runs', X.fit_dir(aid) / ('gate' if gatecheck else 'runs'))
    assert (e / 'validation' / f'{d}.json').is_file(), 'paper-format evaluation receipt missing (written by x3_audit.py)'
    if not gatecheck:
        r = X.read(PKG / 'validation' / f'eval_{aid}_{d}_release.json')
        assert r['passed'] and r['manual_audit'] and X.sha(e / 'runs' / d / 'export/model.safetensors') == r['export_sha256']
    g = {'__name__': '__main__', '__file__': str(E7.OUTER), 'L7_E': e, 'L7_INNER': inner, 'L7_LOAD': E7.L7_LOAD}
    sys.argv = [str(E7.OUTER), '--domain', d, '--worker', '0', '--workers', '2', '--kind', 'eagle']
    exec(compile(E7.outer_source(), str(E7.OUTER), 'exec'), g)


if __name__ == '__main__':
    main()
