#!/usr/bin/env python3
"""Contract diff of L6 against the paper's records (CPU; local).

  python3 -B verify_contracts.py              static part (no node outputs needed); writes audit/static_contract_diff.txt
  python3 -B verify_contracts.py <copy>       + run-time part on a read-only node copy

Static (S):
 S1 every reused source has its pinned SHA-256 (common_l6.PINS).
 S2 closed-form solver: the substituted source differs from regression.py in exactly one line (the output destination);
    the solver contract's code map is the paper's (regression.py/common.py/build_manifest.py = the paper closed-form
    contract, data/reference/paper_closed_form_contract_T4_chat.json).
 S3 Table 22 loop: t1_sweep/train.py is executed unchanged; the four rebound names (R, read, release, load_training) are
    module-level names of the loop (imported from phase2 common / assets); the cell the loop builds from the AUF template
    with the L6 CLI equals the paper cell T1_sweep_auf_n8192_a32_e3 except id (+ recipe.lr for O1 arms) -> printed.
 S4 body LoRA config = the paper's (assets.body_only and dflash_auf32_20260912/model.py build('body_r128'): r 128,
    alpha 2r, dropout 0, bias none, q/k/v/o/gate/up/down), parsed from the paper sources.
 S5 evaluator: evaluate.py executed via its own main(); rebound names HERE/execution_guard/source_hashes/resolve_case; the
    code-map difference between today's paper_expansion directory and the paper's T1 contracts (never-imported files).
Run-time (R, needs a node copy): R1 fit cells/code maps vs the paper cell (audit.check_fit_cell); R2 every L6 evaluation
contract (preflight_eval/, evaluations/) vs the paper T1 contract of its task -> only checkpoint_sha (+ dev: case.eval,
case.cohort, eval_sha) and the allowed code entries may differ; R3 the solve contract vs the paper closed-form contract.

  python3 -B verify_contracts.py --l6b [<copy>]   S1-S5 + the L6b static part; writes audit/static_contract_diff_l6b.txt
L6b (README Amendment A3):
 S6 the paper initializer experiments/dflash_identity_20260915/train.py has its pinned SHA-256; identity_maps is
    torch.eye(ds, dt) repeated over 5 streams (AST), and executed it gives W_i = [I_2560 0] (FP32, 5 x 2,560 ones)
 S7 L6b loop cells: AUF template + recipe.initialization + the L6b CLI == paper cell T1_sweep_auf_n8192_a32_e3 except id,
    recipe.initialization (+ recipe.lr for LR 1e-3)
 S8 L6's contract-bearing files are byte-identical to L6's records: common_l6.py, l6_fit.py, l6_solve.py, l6_eval.py ==
    package_sha256.txt (G0), and common_l6.py, l6_eval.py == the code entries of L6's audited evaluation templates
 S9 l6b_eval.py rebinds only execution_guard and source_hashes (module-level names evaluate.py calls), on top of
    l6_eval.py; L6b code entries are l6/l6b_eval.py, l6/common_l6b.py
Run-time additions: R1 covers L6b cells; R2 allows the two L6b code entries on L6b contracts and checks that an L6b
contract equals L6's template of its task except checkpoint_sha (+ dev fields) and exactly those two entries.
"""
import ast
import difflib
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402
import audit  # noqa: E402
import l6_solve  # noqa: E402


def lora_literal(path, func=None):
    tree = ast.parse(Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'LoraConfig':
            return {k.arg: ast.unparse(k.value) for k in node.keywords}
    raise AssertionError(f'no LoraConfig call in {path}')


L1_KEY = 'rebuttal/runs/l1_lora_sweep_20261107/export_index.py'
L1_PRE_A3 = 'rebuttal/runs/l1_lora_sweep_20261107/audit/pre_a3/export_index.py'


def s1_pins():
    """Every pin strictly, except L1's export_index.py: L1 Amendment A3 (2026-11-08) edited its main() after L6 pinned it.
    The pinned bytes survive as L1's audit/pre_a3/export_index.py, and compare()/gamma() (all that L6 uses) are
    AST-identical in the current file. Reported, not hidden."""
    for g in ('solve', 'local', 'fit', 'eval', 'aggregate'):
        C.verify_pins(g)
    rest = {k: v for k, v in C.PINS.items() if k != L1_KEY}
    assert all(C.sha(C.ROOT / k) == v for k, v in rest.items())
    cur = C.sha(C.ROOT / L1_KEY)
    if cur == C.PINS[L1_KEY]:
        return f'S1 pins OK ({len(C.PINS)} files)'
    assert C.sha(C.ROOT / L1_PRE_A3) == C.PINS[L1_KEY], 'pinned L1 export_index bytes not found'
    fn = lambda p: {n.name: ast.unparse(n) for n in ast.parse((C.ROOT / p).read_text()).body if isinstance(n, ast.FunctionDef)}
    old, new = fn(L1_PRE_A3), fn(L1_KEY)
    assert all(old[k] == new[k] for k in ('compare', 'gamma')), 'L1 compare()/gamma() changed'
    return (f'S1 pins OK ({len(rest)} files); {L1_KEY} changed by L1 Amendment A3 ({cur[:12]}..., main() only; '
            f'compare/gamma AST-identical); pinned bytes {C.PINS[L1_KEY][:12]}... = {L1_PRE_A3} (used by L6b; L6 role '
            f'export / l6_export_audit.py would refuse the current file)')


def static():
    out = []
    out.append(s1_pins())
    original = l6_solve.SOURCE.read_text().splitlines()
    changed = [l for l in difflib.unified_diff(original, l6_solve.substituted_source().splitlines(), lineterm='', n=0)
               if l.startswith(('+', '-')) and not l.startswith(('+++', '---'))]
    assert len(changed) == 2, changed
    out.append('S2 regression.py substitution (only change):\n    ' + '\n    '.join(changed))
    paper = C.read(PKG / 'data/reference/paper_closed_form_contract_T4_chat.json')['code']
    assert paper == {n: C.PINS[f'experiments/dflash_matched_domain_closed_form_20260924/{n}'] for n in paper}
    out.append('S2 solver code map == paper closed-form contract code map')
    loop = ast.parse((C.T1SWEEP / 'train.py').read_text())
    imports = {(n.module, a.name) for n in ast.walk(loop) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert ('common', '*') in imports and ('assets', 'load_training') in imports
    common_src = (C.OLD / 'common.py').read_text()
    assert all(f'def {n}(' in common_src for n in ('read', 'release')) and '\nR=' in common_src
    m = C.read(C.OLD / 'setup/manifest.json')
    paper_cell = C.read(C.T1O / 'reference/paper_reference.json')['fits']['T1_sweep_auf_n8192_a32_e3']['cell']
    for arm, a in C.ARMS.items():
        f = dict(next(x for x in m['fits'] if x['id'] == a['template'])); f['recipe'] = dict(f['recipe'])
        f['id'] = a['cell']; f['recipe'].update(epochs=C.EPOCHS, examples=C.N_TRAIN, lr=a['lr'], anchors=C.ANCHORS)
        diff = C.field_diff(f, paper_cell)
        assert set(diff) <= ({'id'} | ({'recipe.lr'} if a['lr'] != C.PAPER_LR else set())), diff
        out.append(f'S3 {arm}: loop cell vs paper cell T1_sweep_auf_n8192_a32_e3 differs only in {diff} (+ rebuttal block)')
    body = lora_literal(C.OLD / 'assets.py')
    want = dict(r='128', lora_alpha='256', lora_dropout='0', bias="'none'",
                target_modules="['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']")
    assert body == want and {k: repr(v) if isinstance(v, (str, list)) else str(v) for k, v in C.LORA.items()} == want, body
    auf32 = lora_literal(C.ROOT / 'experiments/dflash_auf32_20260912/model.py')
    assert auf32['lora_alpha'] == '2 * rank' and auf32['lora_dropout'] == '0' and auf32['bias'] == "'none'"
    out.append(f'S4 body LoRA config == assets.body_only {body} == auf32 build(body_r128) (alpha = 2r)')
    cur = {p.name: C.sha(p) for p in sorted(C.EXPANSION.glob('*.py'))}
    pc = audit.paper_contract('math')['code']
    diff = sorted(k for k in set(cur) | set(pc) if cur.get(k) != pc.get(k))
    assert set(diff) <= audit.ALLOWED_CODE, diff
    out.append(f'S5 evaluator code map vs paper T1 contracts: differs only in never-imported {diff} (+ l6/l6_eval.py, l6/common_l6.py)')
    return out


def static_l6b():
    import common_l6b as B
    import torch
    out = []
    B.verify_pins()
    tree = ast.parse((C.ROOT / B.IDENTITY_REL).read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'identity_maps')
    src = ast.unparse(fn)
    assert 'torch.eye(ds, dt' in src and '.unsqueeze(0).repeat(5, 1, 1)' in src, src
    w = B.identity_initializer()(2560, 4096)
    eye = torch.zeros(2560, 4096); eye[:, :2560] = torch.eye(2560)
    assert w.dtype == torch.float32 and tuple(w.shape) == (5, 2560, 4096) and all(torch.equal(x, eye) for x in w)
    out.append(f'S6 initializer {B.IDENTITY_REL} sha256 {B.PINS[B.IDENTITY_REL][:16]}...: identity_maps = torch.eye(ds, dt) x 5 '
               '-> W_i = [I_2560 0_2560x1536] (first 2,560 target coordinates, scale 1, FP32)')
    m = C.read(C.OLD / 'setup/manifest.json')
    paper_cell = C.read(C.T1O / 'reference/paper_reference.json')['fits']['T1_sweep_auf_n8192_a32_e3']['cell']
    for arm, a in B.ARMS.items():
        f = dict(next(x for x in m['fits'] if x['id'] == a['template'])); f['recipe'] = dict(f['recipe'], initialization=B.INIT)
        f['id'] = a['cell']; f['recipe'].update(epochs=C.EPOCHS, examples=C.N_TRAIN, lr=a['lr'], anchors=C.ANCHORS)
        diff = C.field_diff(f, paper_cell)
        assert set(diff) == {'id', 'recipe.initialization'} | ({'recipe.lr'} if a['lr'] != C.PAPER_LR else set()), diff
        out.append(f'S7 {arm}: loop cell vs paper cell T1_sweep_auf_n8192_a32_e3 differs only in {diff} (+ rebuttal block); '
                   f'W {"trained jointly with" if a["map_trainable"] else "frozen, behind"} the LoRA')
    g0 = dict(line.split()[::-1] for line in (PKG / 'package_sha256.txt').read_text().splitlines() if line.strip())
    for n in ('common_l6.py', 'l6_fit.py', 'l6_solve.py', 'l6_eval.py'):
        assert C.sha(PKG / n) == g0[f'./{n}'], f'{n} changed since G0: L6 releases would no longer match'
    tmpl = C.read(PKG / 'validation/eval_templates.json')['templates']
    for t in C.TASKS:
        assert {k: v for k, v in tmpl[t]['code'].items() if k.startswith('l6/')} == {f'l6/{n}': C.sha(PKG / n) for n in
                                                                                      ('l6_eval.py', 'common_l6.py')}, t
    out.append('S8 common_l6.py, l6_fit.py, l6_solve.py, l6_eval.py byte-identical to G0 (package_sha256.txt) and to the code '
               'entries of L6\'s audited evaluation templates: every L6 release stays valid')
    ev = ast.parse((PKG / 'l6b_eval.py').read_text())
    rebound = sorted({t.attr for n in ast.walk(ev) if isinstance(n, ast.Assign) for t in n.targets
                      if isinstance(t, ast.Attribute) and getattr(t.value, 'id', None) == 'canonical'})
    assert rebound == ['execution_guard', 'source_hashes'], rebound
    evaluate_src = (C.EXPANSION / 'evaluate.py').read_text()
    assert 'execution_guard(preflight=a.preflight)' in evaluate_src and 'code=source_hashes()' in evaluate_src
    out.append(f'S9 l6b_eval.py rebinds {rebound} on top of l6_eval.py (HERE, resolve_case unchanged); '
               f'added code entries {sorted(B.source_entries())}')
    return out


def runtime(copy):
    import common_l6b as B
    out = []
    tmpl = C.read(PKG / 'validation/eval_templates.json')['templates']
    for f in sorted((copy / 'runs').glob('*/summary.json')) + sorted((copy / 'validation_fits').glob('*/summary.json')):
        arm = next((k for k, v in list(C.ARMS.items()) + list(B.ARMS.items()) if v['cell'] == f.parent.name), None)
        if arm:
            r = audit.check_fit_cell(copy, arm, preflight='validation_fits' in str(f))
            out.append(f'R1 {f.parent.parent.name}/{f.parent.name}: cell diff {r["cell_diff"]} code diff {r["code_diff"]} '
                       f'{"OK" if r["cell_ok"] and r["code_ok"] and r["contract_ok"] else "MISMATCH"}')
    for folder in ('preflight_eval', 'evaluations'):
        for f in sorted((copy / folder).glob('*/part0.json')):
            c = C.read(f)['contract']
            task = next(t for t in C.TASKS if c['case']['eval'] in (C.CONF_FILES[t], C.DEV_FILES[t]))
            fields, code = audit.contract_diff(c, audit.paper_contract(task, native=c['method'] == 'native'))
            dev = {'case.eval', 'case.cohort', 'eval_sha'} if c['case'].get('cohort') else set()
            l6b = audit.is_l6b(c)
            ok = set(fields) <= ({'checkpoint_sha', 'timing_pass'} | dev) and \
                set(code) <= (audit.ALLOWED_CODE_L6B if l6b else audit.ALLOWED_CODE)
            if l6b and c['method'] == 'mapped':
                f6, c6 = audit.contract_diff(c, tmpl[task])
                ok = ok and set(f6) <= ({'checkpoint_sha'} | dev) and set(c6) == audit.L6B_CODE
            out.append(f'R2 {folder}/{f.parent.name[:12]} {task} {c["method"]}: fields {fields} code {code} {"OK" if ok else "MISMATCH"}')
    for pf in (True, False):
        d = copy / 'solve' / ('preflight' if pf else 'fits') / C.SOLVE_RUN / 'contract.json'
        if d.exists():
            c, p = C.read(d), C.read(PKG / 'data/reference/paper_closed_form_contract_T4_chat.json')
            out.append(f'R3 solve{" preflight" if pf else ""} contract vs paper closed form differs in {C.field_diff(c, p)}')
    return out


def main():
    l6b = '--l6b' in sys.argv
    args = [x for x in sys.argv[1:] if x != '--l6b']
    lines = static() + (static_l6b() if l6b else [])
    text = '\n'.join(lines)
    (PKG / 'audit').mkdir(exist_ok=True)
    (PKG / ('audit/static_contract_diff_l6b.txt' if l6b else 'audit/static_contract_diff.txt')).write_text(text + '\n')
    print(text)
    if args:
        print('\n'.join(runtime(Path(args[0]))))
    print('STATIC_CONTRACTS_OK' + (' L6B_STATIC_OK' if l6b else ''))


if __name__ == '__main__':
    main()
