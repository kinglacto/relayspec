#!/usr/bin/env python3
"""E9/L8 evaluation wrapper: runs the UNCHANGED canonical evaluator experiments/paper_expansion_20260919/evaluate.py
(the code of every Table 2 / Table 21 LoRA-target cell) via its own main().

  python e9_eval.py --domain {nacha,medical} --method {native,mapped} [--checkpoint .../fits/<run>/export/model.safetensors] \
      --temperature 0 --timing-pass P [--preflight]
  python e9_eval.py --domain math --method native --temperature 0 --timing-pass 0 --preflight     (identity check vs L1)
  python e9_eval.py --base-target --size {4b,8b} --domain <d> --method native --temperature 0 --timing-pass 0   (headroom)

evaluate.py is compiled from its original path (__file__ = that path, so its own source_hashes() still hashes the
canonical directory) with ONE AST change: the literal --domain choices list ['math','kicad','nanocoder','codealpaca']
becomes the name DOMAIN_CHOICES (= that list + nacha, medical); substituting it back gives an AST identical to the
file (test_cpu.py T5, verify_contracts.py S3). Rebound module-level names:
  resolve_case    -> new domains: common_e9.e9_case (canonical 4B case layout; adapter/eval/warmup of the new target);
                     paper domains: the canonical case, unchanged; --base-target: the canonical (or E9) case with
                     adapter=None and the marker 'e9_headroom': 'base_target' (README 2.6; needs its own flag)
  HERE            -> this package (evaluations/, preflight_eval/, validation/eval_<key>_release.json)
  execution_guard -> this package's policy (eval_preflight / eval_test / headroom_base_eval) + Slurm check
  source_hashes   -> canonical hashes + e9/e9_eval.py, e9/common_e9.py and the four E9 evaluation/warmup files
Greedy, cap 2,048, BF16 SDPA, seed 0, the two 64-token warmups and the timer are the evaluator's own.
"""
import ast
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
X = ROOT / 'experiments/paper_expansion_20260919'
SOURCE = X / 'evaluate.py'
PAPER_DOMAIN_CHOICES = ['math', 'kicad', 'nanocoder', 'codealpaca']
sys.path.insert(0, str(HERE))
import common_e9  # noqa: E402
from common_e9 import DOMAINS, EVAL, WARMUP, sha  # noqa: E402

DOMAIN_CHOICES = PAPER_DOMAIN_CHOICES + DOMAINS
CHOICES_LINE = 46


class _Choices(ast.NodeTransformer):
    def __init__(self):
        self.lines = []

    def visit_Call(self, node):
        self.generic_visit(node)
        if (getattr(node.func, 'attr', None) == 'add_argument' and node.args and getattr(node.args[0], 'value', None) == '--domain'):
            for kw in node.keywords:
                if kw.arg == 'choices' and isinstance(kw.value, ast.List) and \
                        [getattr(e, 'value', None) for e in kw.value.elts] == PAPER_DOMAIN_CHOICES:
                    self.lines.append(kw.value.lineno)
                    kw.value = ast.copy_location(ast.Name(id='DOMAIN_CHOICES', ctx=ast.Load()), kw.value)
        return node


def transformed_tree(source=None):
    source = SOURCE.read_text() if source is None else source
    t = _Choices()
    new = ast.fix_missing_locations(t.visit(ast.parse(source)))
    assert t.lines == [CHOICES_LINE], f'unexpected --domain choices at {t.lines}'
    return ast.parse(source), new


def _pop_flag(flag):
    if flag in sys.argv:
        sys.argv.remove(flag)
        return True
    return False


BASE = _pop_flag('--base-target') if __name__ == '__main__' else False


def build_module():
    _, tree = transformed_tree()
    mod = types.ModuleType('evaluate')
    mod.__file__ = str(SOURCE)
    mod.DOMAIN_CHOICES = list(DOMAIN_CHOICES)
    sys.path.insert(0, str(X))
    exec(compile(tree, str(SOURCE), 'exec'), mod.__dict__)
    sys.modules['evaluate'] = mod
    return mod


def install(mod, base=False):
    canonical_case = mod.resolve_case
    canonical_hashes = mod.source_hashes

    def resolve_case(a):
        if a.pair:
            raise RuntimeError('E9 evaluates LoRA targets only')
        if a.temperature != 0:
            raise RuntimeError('E9 is greedy (temperature 0)')
        case = common_e9.e9_case(a.domain) if (a.size == '4b' and a.domain in DOMAINS) else canonical_case(a)
        if base:
            assert a.method == 'native', 'headroom runs measure the unadapted drafter only'
            case = dict(case, adapter=None, e9_headroom='base_target')
        return case

    def execution_guard(preflight=False):
        if base:
            common_e9.guard('headroom_base_eval_authorized')
        else:
            common_e9.guard('eval_preflight_authorized' if preflight else 'eval_test_authorized')

    def source_hashes():
        extra = {'e9/e9_eval.py': sha(__file__), 'e9/common_e9.py': sha(HERE / 'common_e9.py')}
        for d in DOMAINS:
            extra[f'e9/{EVAL[d]}'.replace('rebuttal/runs/e9_new_targets_20261107/', '')] = sha(ROOT / EVAL[d])
            extra[f'e9/{WARMUP[d]}'.replace('rebuttal/runs/e9_new_targets_20261107/', '')] = sha(ROOT / WARMUP[d])
        return dict(canonical_hashes(), **extra)

    mod.resolve_case = resolve_case
    mod.HERE = HERE
    mod.execution_guard = execution_guard
    mod.source_hashes = source_hashes
    return mod


if __name__ == '__main__':
    import pinned
    pinned.verify('eval')
    dom = sys.argv[sys.argv.index('--domain') + 1]
    if BASE:
        assert '--checkpoint' not in sys.argv, 'headroom runs measure the unadapted drafter only'
    elif dom not in DOMAINS:
        # paper domains only for the bounded identity check against L1's audited preflight of the same cell
        assert dom == 'math' and '--preflight' in sys.argv, 'paper domains: identity preflight only'
    install(build_module(), BASE).main()
