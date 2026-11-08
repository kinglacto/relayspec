"""Binding between E4 and the partner's (unchanged) Table 6 code. Stdlib only.

The partner tree is not readable yet (README section 2), so nothing in this package hard-codes a partner path, option name or
file format. At G1 the operator fills binding/partner_binding.json (schema: binding/partner_binding.template.json) from the
intake report; bind_check.py then proves, cell by cell, that every E4 command equals the recorded command of the paper cell it
copies except for the pre-registered loss switch, output locations and (evaluation only) the checkpoint path.

Two ways the loss can be switched; the binding states which one applies per arm:
  'option'        the partner trainer already exposes the objective (the frozen SD2 arm was trained with both AUF and KL, so the
                  SD2 trainer is expected to have it): the E4 argv differs from the paper argv in that one option only.
  'substitution'  the loss is hard-coded (possible for the OmniDraft trainer): ast_substitute() rebinds every reference to the
                  loss callable in the unchanged trainer source to the partner's AUF (or a reviewed adapter calling it) and adds
                  one import; ast_diff() proves that nothing else changed. The source is executed with its original __file__.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path

PLACEHOLDERS = ('{PARTNER}', '{RUN}', '{PKG}', '{NODE_RUNS}')
STAGES = ('capture', 'fit', 'eval')


def parse_argv(argv):
    """argv list -> (positionals, {option: value or [values]}). '--k=v', '--k v' and bare flags (True) are understood."""
    pos, opt, i = [], {}, 0
    while i < len(argv):
        tok = str(argv[i])
        if tok.startswith('--'):
            if '=' in tok:
                k, v = tok.split('=', 1)
            elif i + 1 < len(argv) and not str(argv[i + 1]).startswith('--'):
                k, v = tok, str(argv[i + 1]); i += 1
            else:
                k, v = tok, True
            if k in opt:
                opt[k] = (opt[k] if isinstance(opt[k], list) else [opt[k]]) + [v]
            else:
                opt[k] = v
        else:
            pos.append(tok)
        i += 1
    return pos, opt


def argv_diff(paper, e4):
    """{key: (paper value, e4 value)} for every differing option; positionals under '_positional'."""
    pp, po = parse_argv(paper)
    ep, eo = parse_argv(e4)
    d = {k: (po.get(k), eo.get(k)) for k in sorted(set(po) | set(eo)) if po.get(k) != eo.get(k)}
    if pp != ep:
        d['_positional'] = (pp, ep)
    return d


def normalize(paper_argv, path_map):
    """Map the paper run's absolute locations onto the staged copy ({PARTNER}/...), longest prefix first. path_map is part of
    the reviewed binding; it changes locations only (content identity is enforced by the pins / the A2 recapture audit)."""
    out = []
    for tok in paper_argv:
        s = str(tok)
        for old in sorted(path_map, key=len, reverse=True):
            if old in s:
                s = s.replace(old, path_map[old])
        out.append(s)
    return out


def check_cell(paper_argv, argv, allowed, required=None, path_map=None):
    """Return a list of problems. `allowed`: option names that may differ. `required`: {option: (paper, e4)} that MUST differ
    exactly so (the loss switch)."""
    problems = []
    d = argv_diff(normalize(paper_argv, path_map or {}), argv)
    for k, (pv, ev) in d.items():
        if k not in allowed:
            problems.append(f'{k}: paper {pv!r} -> e4 {ev!r} is not an allowed change')
    for k, (pv, ev) in (required or {}).items():
        if d.get(k) != (pv, ev):
            problems.append(f'{k}: required change {pv!r} -> {ev!r} not found (diff {d.get(k)!r})')
    return problems


def _names(tree, name):
    return [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == name]


def ast_substitute(source, target, replacement_module, replacement_name):
    """Rebind every load of the module-level name `target` to `replacement_name` imported from `replacement_module`.
    Returns the new source. The definition of `target` (if any) is left in place, unchanged and unused."""
    tree = ast.parse(source)
    alias = f'_e4_auf_{replacement_name}'
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == target and isinstance(node.ctx, ast.Load):
            node.id = alias; n += 1
    if n == 0:
        raise ValueError(f'{target} is never loaded in the trainer source')
    imp = ast.ImportFrom(module=replacement_module, names=[ast.alias(name=replacement_name, asname=alias)], level=0)
    body = tree.body
    k = 1 if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
              and isinstance(body[0].value.value, str)) else 0          # after the module docstring
    while k < len(body) and isinstance(body[k], ast.ImportFrom) and body[k].module == '__future__':
        k += 1                                                           # and after __future__ imports
    body.insert(k, imp)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree), n


def ast_diff(original, transformed, target, replacement_module, replacement_name):
    """Prove that `transformed` == `original` except for the substitution. Returns (ok, details).
    Method: undo the substitution on the transformed AST (rename the alias back, drop the one inserted import) and require
    ast.dump equality with the original AST."""
    alias = f'_e4_auf_{replacement_name}'
    t = ast.parse(transformed)
    inserted = [i for i, s in enumerate(t.body) if isinstance(s, ast.ImportFrom) and s.module == replacement_module
                and [(a.name, a.asname) for a in s.names] == [(replacement_name, alias)]]
    if len(inserted) != 1:
        return False, f'expected exactly one inserted import, found {len(inserted)}'
    del t.body[inserted[0]]
    renamed = 0
    for node in ast.walk(t):
        if isinstance(node, ast.Name) and node.id == alias:
            node.id = target; renamed += 1
    o = ast.parse(original)
    same = ast.dump(o, include_attributes=False) == ast.dump(t, include_attributes=False)
    loads = len([n for n in _names(o, target) if isinstance(n.ctx, ast.Load)])
    return same and renamed == loads, dict(identical_after_undo=same, rebound_loads=renamed, original_loads=loads)


def resolve(argv, mapping):
    out = []
    for tok in argv:
        s = str(tok)
        for k, v in mapping.items():
            s = s.replace(k, v)
        out.append(s)
    return out


def load_binding(path):
    b = json.loads(Path(path).read_text())
    for key in ('case', 'share_path', 'python', 'pins', 'allowed_changes', 'output_options', 'loss_switch', 'cells',
                'result_schema', 'preflight_overrides'):
        if key not in b:
            raise KeyError(f'binding misses {key}')
    return b


def binding_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cell(binding, stage, arm, task, key):
    """key: seed (fit/eval of trained arms) or pass index (unadapted) as str; capture cells use key 'all'."""
    return binding['cells'][stage][arm][task][str(key)]


def deep(x):
    return copy.deepcopy(x)


# ---------------------------------------------------------------------------------------------------------------------
# Amendment 2 (2026-11-07): path rebinding of the partner sources.
# The partner scripts hard-code their locations (ROOT = Path.home()/"sd2_baseline", literal /tmp/mukund.hebbar/...,
# ROOT/"results", ROOT/"modules*"). A rule rebinds one string constant, identified by its exact value and its scope
# (assign:<NAME> = inside a module-level assignment to NAME, def:<name> = inside function <name>), to a new value; the
# rule's `count` is the exact number of matching constants. An absolute replacement makes pathlib drop the left
# operand (ROOT / "/abs" == "/abs"), so `ROOT / "results"` -> `ROOT / "{RUN}/results"` moves only that location.
# ast_rebind_diff proves that the transformed source differs from the partner source in exactly these constants.
# ---------------------------------------------------------------------------------------------------------------------
FORBIDDEN_SUBSTRINGS = ('/tmp/mukund.hebbar', '/home/mukund.hebbar')
ROOT_CONSTANT = 'sd2_baseline'


def _child_scope(parent, child, scope):
    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return f'def:{child.name}'
    if isinstance(child, ast.ClassDef):
        return f'class:{child.name}'
    if isinstance(parent, ast.Module) and isinstance(child, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = child.targets if isinstance(child, ast.Assign) else [child.target]
        names = [t.id for t in targets if isinstance(t, ast.Name)]
        return f'assign:{names[0]}' if names else scope
    return scope


def _docstring_ids(tree):
    ids = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body:
            s = n.body[0]
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
                ids.add(id(s.value))
    return ids


def scoped_constants(tree):
    """[(scope, Constant node)] for every str constant, in a deterministic order."""
    out = []

    def rec(node, scope):
        for _, value in ast.iter_fields(node):
            for ch in (value if isinstance(value, list) else [value]):
                if isinstance(ch, ast.AST):
                    s = _child_scope(node, ch, scope)
                    if isinstance(ch, ast.Constant) and isinstance(ch.value, str):
                        out.append((s, ch))
                    rec(ch, s)
    rec(tree, 'module')
    return out


def ast_rebind(source, rules):
    """Apply rules [{scope, value, new, count}] to `source`; returns the new source text. Raises if a rule's match
    count differs from `count`."""
    tree = ast.parse(source)
    consts = scoped_constants(tree)
    for r in rules:
        hits = [n for s, n in consts if s == r['scope'] and n.value == r['value']]
        if len(hits) != int(r['count']):
            raise ValueError(f"rule {r['scope']} {r['value']!r}: {len(hits)} matches, expected {r['count']}")
        for n in hits:
            n.value = r['new']
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


class _Mismatch(Exception):
    pass


def _parallel(a, b, scope, parent, diffs):
    if type(a) is not type(b):
        raise _Mismatch(f'{scope}: {type(a).__name__} vs {type(b).__name__}')
    if isinstance(a, list):
        if len(a) != len(b):
            raise _Mismatch(f'{scope}: list length {len(a)} vs {len(b)}')
        for x, y in zip(a, b):
            _parallel(x, y, _child_scope(parent, x, scope) if isinstance(x, ast.AST) else scope, parent, diffs)
        return
    if not isinstance(a, ast.AST):
        if a != b:
            raise _Mismatch(f'{scope}: {a!r} vs {b!r}')
        return
    if isinstance(a, ast.Constant):
        if type(a.value) is type(b.value) and a.value == b.value:
            return
        if isinstance(a.value, str) and isinstance(b.value, str):
            diffs.append((scope, a.value, b.value)); return
        raise _Mismatch(f'{scope}: constant {a.value!r} vs {b.value!r}')
    for f in a._fields:
        va, vb = getattr(a, f, None), getattr(b, f, None)
        if isinstance(va, ast.AST):
            _parallel(va, vb, _child_scope(a, va, scope), a, diffs)
        elif isinstance(va, list):
            if not isinstance(vb, list) or len(va) != len(vb):
                raise _Mismatch(f'{scope}: field {f} differs')
            for x, y in zip(va, vb):
                if isinstance(x, ast.AST):
                    _parallel(x, y, _child_scope(a, x, scope), a, diffs)
                elif x != y:
                    raise _Mismatch(f'{scope}: field {f} {x!r} vs {y!r}')
        elif va != vb:
            raise _Mismatch(f'{scope}: field {f} {va!r} vs {vb!r}')


def ast_rebind_diff(original, transformed, rules):
    """Prove `transformed` == `original` except for the rule substitutions (exact multiset). Returns (ok, details)."""
    diffs = []
    try:
        _parallel(ast.parse(original), ast.parse(transformed), 'module', None, diffs)
    except _Mismatch as e:
        return False, dict(error=f'structural difference: {e}')
    want = {}
    for r in rules:
        k = (r['scope'], r['value'], r['new'])
        want[k] = want.get(k, 0) + int(r['count'])
    got = {}
    for k in diffs:
        got[k] = got.get(k, 0) + 1
    ok = got == want
    return ok, dict(rebound=len(diffs), expected=sum(want.values()), unexpected=[list(k) for k in got if k not in want],
                    missing=[list(k) for k in want if got.get(k) != want[k]])


def forbidden_constants(source):
    """Non-docstring constants that still name a partner location, `sd2_baseline` constants (un-rebound ROOT) and
    Path.home() calls that are not joined with an absolute constant. Empty list = safe to execute."""
    tree = ast.parse(source)
    doc = _docstring_ids(tree)
    bad = [(s, n.value) for s, n in scoped_constants(tree) if id(n) not in doc
           and (any(f in n.value for f in FORBIDDEN_SUBSTRINGS) or n.value == ROOT_CONSTANT)]
    ok_home = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and isinstance(n.right, ast.Constant) \
                and isinstance(n.right.value, str) and n.right.value.startswith('/'):
            ok_home.add(id(n.left))
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ('home', 'expanduser') \
                and id(n) not in ok_home:
            bad.append(('call', ast.unparse(n)))
    return bad


def prepare_partner_source(source, rules, loss=None):
    """Path rebinding (+ optional loss substitution) with both proofs and the forbidden-location check.
    Returns (new_source, report); raises ValueError if any proof or check fails."""
    rebound = ast_rebind(source, rules) if rules else source
    ok, det = ast_rebind_diff(source, rebound, rules or [])
    rep = dict(rebind=det)
    if not ok:
        raise ValueError(f'path-rebinding proof failed: {det}')
    final = rebound
    if loss:
        final, n = ast_substitute(rebound, loss['target'], loss['module'], loss['name'])
        ok2, det2 = ast_diff(rebound, final, loss['target'], loss['module'], loss['name'])
        rep['loss'] = dict(det2, rebound=n)
        if not ok2:
            raise ValueError(f'loss-substitution proof failed: {det2}')
    bad = forbidden_constants(final)
    rep['forbidden'] = bad
    if bad:
        raise ValueError(f'partner locations remain after rebinding: {bad[:5]}')
    return final, rep


def merged_rules(binding, stage, arm):
    """{partner file: [rules]} = path_rebind.common overridden per (scope, value) by path_rebind.by_cell[stage/arm]."""
    pr = binding.get('path_rebind', {})
    out = {}
    for src in (pr.get('common', {}), pr.get('by_cell', {}).get(f'{stage}/{arm}', {})):
        for f, rules in src.items():
            cur = {(r['scope'], r['value']): r for r in out.get(f, [])}
            for r in rules:
                cur[(r['scope'], r['value'])] = r
            out[f] = list(cur.values())
    return out
