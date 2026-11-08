#!/usr/bin/env python3
"""Amendment 2 (2026-11-07): the launcher for every partner command (capture, fit, evaluation).

Runs the partner script UNCHANGED except for the reviewed path constants (binding path_rebind, resolved per run by
e4_run.py into <run>/rebind.json) and, for the OmniDraft fit only, the reviewed loss substitution (binding loss_switch).
Same pattern as e4_loss_swap.py, extended to every partner module the script imports:

  * a meta-path finder serves every top-level module that lives in the staged partner tree (build, eval_speedup, ...);
    each source is transformed by binding_lib.prepare_partner_source: path rules applied, AST proof that only those
    constants changed, loss-substitution proof if any, and a refusal if a /tmp/mukund.hebbar or /home/mukund.hebbar
    constant, an un-rebound "sd2_baseline" ROOT or a bare Path.home() remains;
  * the main script gets the same treatment and runs with its original __file__ and argv (as `python script ...`).

  e4_partner_exec.py --spec <run>/rebind.json -- <partner script> <script arguments>

rebind.json: {"partner": <staged tree>, "rules": {<file>: [{scope, value, new, count, role}]}, "loss": null |
{"file", "target", "module", "name"}}. Rank 0 prints one E4_PARTNER_EXEC line (proof details) to stderr.
"""
import importlib.abc
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import binding_lib as bl  # noqa: E402

REPORT = {}


class _Loader(importlib.abc.Loader):
    def __init__(self, path, rel, rules):
        self.path, self.rel, self.rules = path, rel, rules

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        src, rep = bl.prepare_partner_source(self.path.read_text(), self.rules)
        REPORT[self.rel] = rep
        exec(compile(src, str(self.path), 'exec'), module.__dict__)


class PartnerFinder(importlib.abc.MetaPathFinder):
    """Serves top-level modules whose file is <partner>/<name>.py (the paper runs had the tree first on sys.path)."""

    def __init__(self, root, rules):
        self.root, self.rules = Path(root), rules

    def find_spec(self, name, path=None, target=None):
        if '.' in name:
            return None
        f = self.root / f'{name}.py'
        if not f.is_file():
            return None
        return importlib.util.spec_from_file_location(name, f, loader=_Loader(f, f.name, self.rules.get(f.name, [])))


def main():
    if '--' not in sys.argv:
        raise SystemExit('usage: e4_partner_exec.py --spec <rebind.json> -- <script> <args>')
    i = sys.argv.index('--')
    head, rest = sys.argv[1:i], sys.argv[i + 1:]
    if len(head) != 2 or head[0] != '--spec' or not rest:
        raise SystemExit('usage: e4_partner_exec.py --spec <rebind.json> -- <script> <args>')
    spec = json.loads(Path(head[1]).read_text())
    root = Path(spec['partner']).resolve()
    script = Path(rest[0]).resolve()
    if script.parent != root:
        raise SystemExit(f'{script} is not a top-level script of the staged partner tree {root}')
    rules = spec['rules']
    loss = spec.get('loss')
    if loss and loss['file'] != script.name:
        raise SystemExit(f"loss substitution is bound to {loss['file']}, not {script.name}")
    sys.meta_path.insert(0, PartnerFinder(root, rules))
    src, rep = bl.prepare_partner_source(script.read_text(), rules.get(script.name, []), loss)
    REPORT[script.name] = rep
    sys.argv = [str(script)] + rest[1:]
    sys.path.insert(0, str(root))
    g = {'__name__': '__main__', '__file__': str(script), '__builtins__': __builtins__}
    code = compile(src, str(script), 'exec')
    try:
        exec(code, g)
    finally:
        if os.environ.get('RANK', '0') == '0':
            print('E4_PARTNER_EXEC ' + json.dumps(dict(script=script.name, loss=loss, modules=REPORT), sort_keys=True),
                  file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
