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


def static():
    out = []
    C.verify_pins(); out.append(f'S1 pins OK ({len(C.PINS)} files)')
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


def runtime(copy):
    out = []
    for f in sorted((copy / 'runs').glob('*/summary.json')) + sorted((copy / 'validation_fits').glob('*/summary.json')):
        arm = next((k for k, v in C.ARMS.items() if v['cell'] == f.parent.name), None)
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
            ok = set(fields) <= ({'checkpoint_sha', 'timing_pass'} | dev) and set(code) <= audit.ALLOWED_CODE
            out.append(f'R2 {folder}/{f.parent.name[:12]} {task} {c["method"]}: fields {fields} code {code} {"OK" if ok else "MISMATCH"}')
    for pf in (True, False):
        d = copy / 'solve' / ('preflight' if pf else 'fits') / C.SOLVE_RUN / 'contract.json'
        if d.exists():
            c, p = C.read(d), C.read(PKG / 'data/reference/paper_closed_form_contract_T4_chat.json')
            out.append(f'R3 solve{" preflight" if pf else ""} contract vs paper closed form differs in {C.field_diff(c, p)}')
    return out


def main():
    lines = static()
    text = '\n'.join(lines)
    (PKG / 'audit').mkdir(exist_ok=True)
    (PKG / 'audit/static_contract_diff.txt').write_text(text + '\n')
    print(text)
    if len(sys.argv) > 1:
        print('\n'.join(runtime(Path(sys.argv[1]))))
    print('STATIC_CONTRACTS_OK')


if __name__ == '__main__':
    main()
