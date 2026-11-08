#!/usr/bin/env python3
"""Substitution-mode launcher (only if the binding says loss_switch.<arm>.mode == 'substitution').

Runs the partner trainer's UNCHANGED source with exactly one rebinding: every load of the module-level loss name `--target`
refers to `--name` imported from `--module` (the partner AUF used by the Table 6 RelaySpec/SD2+AUF runs, or the reviewed
adapter that calls it). binding_lib.ast_diff proves before execution that nothing else differs; the source runs with its
original __file__ and sys.argv[0], so paths, seeds and DDP setup behave as in the paper runs.

  e4_loss_swap.py --trainer <file> --target <name> --module <module> --name <callable> -- <trainer arguments>
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import binding_lib as bl  # noqa: E402


def main():
    if '--' not in sys.argv:
        raise SystemExit('usage: e4_loss_swap.py --trainer F --target T --module M --name N -- <trainer args>')
    i = sys.argv.index('--')
    ap = argparse.ArgumentParser()
    for k in ('--trainer', '--target', '--module', '--name'):
        ap.add_argument(k, required=True)
    a = ap.parse_args(sys.argv[1:i])
    rest = sys.argv[i + 1:]
    trainer = str(Path(a.trainer).resolve())
    src = Path(trainer).read_text()
    new, n = bl.ast_substitute(src, a.target, a.module, a.name)
    ok, det = bl.ast_diff(src, new, a.target, a.module, a.name)
    if not ok:
        raise SystemExit(f'AST proof failed: {det}')
    if os.environ.get('RANK', '0') == '0':
        print('E4_LOSS_SWAP ' + json.dumps(dict(trainer=trainer, target=a.target, module=a.module, name=a.name, rebound=n, proof=det)),
              file=sys.stderr, flush=True)
    sys.argv = [trainer] + rest
    sys.path.insert(0, str(Path(trainer).parent))
    g = {'__name__': '__main__', '__file__': trainer, '__builtins__': __builtins__}
    exec(compile(new, trainer, 'exec'), g)


if __name__ == '__main__':
    main()
