"""Load the canonical evaluator / collector with the T4 tokenizer bridge enabled for the new pair T5 -- and nothing else.

The paper's cross-model scripts key the bridge on the literal pair name 'T4' and restrict --pair to ['T1','T2','T4']:
  evaluate.py         4 comparisons  a.pair == 'T4'   (sampled-bridge refusal, --profile-bridge check, bridge_generator_sha,
                                                       the cross_generate switch) + the --pair choices list
  collect_missing.py  3 comparisons  a.scope == 'T4' (alignment-file pin, aligned_blocks) and a.scope != 'T4' (identical-
                                                       vocab assertion) + the --scope choices list
load() compiles the ORIGINAL source (sha256-pinned, __file__ = the original path) after ONE AST transformation:
  X == 'T4'  ->  X in BRIDGE        X != 'T4'  ->  X not in BRIDGE        choices=[...,'T4'] -> choices=PAIRS
with BRIDGE = ('T4', 'T5') and PAIRS = the original list + ['T3', 'T5']. For every pair the paper used (T1, T2, T4),
`X in ('T4','T5')` is exactly `X == 'T4'`, so the paper's own runs are unaffected; inverse() maps the transformed AST back to
an AST identical to the original (test_cpu.py T2, verify_contracts.py S2). After execution, the module-level `read` is
rebound so that configs/T5.json resolves to this package's data/configs/T5.json (the paper's configs directory is not
written); every other path is read unchanged.
"""
import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402

EXPECTED = {'evaluate.py': dict(eq=4, ne=0, choices=['T1', 'T2', 'T4']),
            'collect_missing.py': dict(eq=2, ne=1, choices=['4b_math', '4b_kicad', '4b_nanocoder', '8b_math', '8b_codealpaca', 'T1', 'T2', 'T4'])}
T5_PATH = E.PHASE2 / 'configs/T5.json'
T6_PATH = E.PHASE2 / 'configs/T6.json'   # Amendment A3: resolves to data/configs/T6.json


class _Bridge(ast.NodeTransformer):
    def __init__(self, choices):
        self.eq = self.ne = 0
        self.choices = choices
        self.choice_sites = 0

    def visit_Compare(self, node):
        self.generic_visit(node)
        if (len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)) and isinstance(node.comparators[0], ast.Constant)
                and node.comparators[0].value == 'T4' and isinstance(node.left, ast.Attribute) and node.left.attr in ('pair', 'scope')):
            if isinstance(node.ops[0], ast.Eq):
                self.eq += 1; op = ast.In()
            else:
                self.ne += 1; op = ast.NotIn()
            return ast.copy_location(ast.Compare(left=node.left, ops=[op], comparators=[ast.Name(id='BRIDGE', ctx=ast.Load())]), node)
        return node

    def visit_keyword(self, node):
        self.generic_visit(node)
        if node.arg == 'choices' and isinstance(node.value, ast.List) and [getattr(e, 'value', None) for e in node.value.elts] == self.choices:
            self.choice_sites += 1
            node.value = ast.copy_location(ast.Name(id='PAIRS', ctx=ast.Load()), node.value)
        return node


class _Inverse(ast.NodeTransformer):
    def __init__(self, choices):
        self.choices = choices

    def visit_Compare(self, node):
        self.generic_visit(node)
        if len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)) and isinstance(node.comparators[0], ast.Name) \
                and node.comparators[0].id == 'BRIDGE':
            op = ast.Eq() if isinstance(node.ops[0], ast.In) else ast.NotEq()
            return ast.copy_location(ast.Compare(left=node.left, ops=[op], comparators=[ast.Constant(value='T4')]), node)
        return node

    def visit_keyword(self, node):
        self.generic_visit(node)
        if node.arg == 'choices' and isinstance(node.value, ast.Name) and node.value.id == 'PAIRS':
            node.value = ast.List(elts=[ast.Constant(value=c) for c in self.choices], ctx=ast.Load())
        return node


def transformed(name):
    path = E.EXPANSION / name
    assert E.sha(path) == E.PINS[f'experiments/paper_expansion_20260919/{name}'], name
    source = path.read_text()
    exp = EXPECTED[name]
    t = _Bridge(exp['choices'])
    tree = ast.fix_missing_locations(t.visit(ast.parse(source, filename=str(path))))
    assert (t.eq, t.ne, t.choice_sites) == (exp['eq'], exp['ne'], 1), (name, t.eq, t.ne, t.choice_sites)
    return source, tree


def inverse(name, tree):
    return ast.fix_missing_locations(_Inverse(EXPECTED[name]['choices']).visit(tree))


def redirect_read(original):
    t5 = E.read(HERE / 'data/configs/T5.json')
    t6 = E.read(HERE / 'data/configs/T6.json')   # Amendment A3 (E7b)

    def read(path):
        p = Path(path)
        if p == T5_PATH or str(p).endswith('experiments/dflash_phase2_20260913/configs/T5.json'):
            return dict(t5)
        if p == T6_PATH or str(p).endswith('experiments/dflash_phase2_20260913/configs/T6.json'):
            return dict(t6)
        return original(path)
    return read


def load(name, module_name):
    """Execute the transformed module as `module_name` (registered in sys.modules) and rebind its `read`."""
    import types
    _, tree = transformed(name)
    path = E.EXPANSION / name
    sys.path.insert(0, str(E.EXPANSION))
    mod = types.ModuleType(module_name)
    mod.__file__ = str(path)
    mod.__dict__['BRIDGE'] = E.BRIDGE
    mod.__dict__['PAIRS'] = EXPECTED[name]['choices'] + ['T3', 'T5', 'T6']   # T6: Amendment A3
    sys.modules[module_name] = mod
    # `from common import *` must bind paper_expansion's common.py (another 'common' may already be imported, e.g. the
    # Phase-2 common.py imported by the canonical evaluator itself); the previous entry is restored afterwards.
    previous = sys.modules.get('common')
    if previous is not None and Path(getattr(previous, '__file__', '') or '').resolve() != (E.EXPANSION / 'common.py').resolve():
        del sys.modules['common']
    try:
        exec(compile(tree, str(path), 'exec'), mod.__dict__)
    finally:
        if previous is not None:
            sys.modules['common'] = previous
    assert Path(mod.__dict__['HERE']).resolve() == E.EXPANSION.resolve(), 'wrong common module bound'
    mod.read = redirect_read(mod.read)
    return mod
