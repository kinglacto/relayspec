#!/usr/bin/env python3
"""Contract diff against L1 and the paper (CPU, local). Prints every differing field; fails on any unexpected one.

  python3 verify_contracts.py                      static part (code-level identity; runs now)
  python3 verify_contracts.py <node package copy>  + fit and evaluation contracts of the run

Static:
  S1  fit_lora.py: our compiled tree = L1's tree + (512 -> STEPS at lines 140/162x3, 4096 -> EXAMPLES at lines 94/203).
      Back-substituting STEPS=512, EXAMPLES=4096 gives L1's tree exactly (at N = 4,096 the code is L1's); also
      back-substituting LR=1e-4, KINDS=paper list gives the paper's fit_lora.py tree exactly.
  S2  evaluation wrapper: on-task case == canonical case; off-task case differs in exactly {eval, l5_workload}.
  S3  schedule: for every N in {16,128,512,2048,4096} and every update k = 1..N/8 the learning rate of the compiled
      line 162 equals the small-data trainer's (experiments/dflash_small_scaling_20260916/p1/train.py line 71, run by
      worker.sh with --epochs 1 --max-steps N/8) exactly; the batch iterator yields N/4 microbatches per rank (N/8
      updates) and visits each of the N manifest items exactly once.
Run-time (node copy):
  C1  fit contracts (preflights + fits): reconstructed (digest) and compared with L1's contract for the same target,
      kind and LR on the full subset-43 manifest: allowed = manifest and implementation.l45/*; and with the paper's
      subset-43 fit contract of the same kind: allowed = manifest, lr, implementation.l1/*, implementation.l45/*, AUX.
  C2  evaluation contracts vs the paper's 4B contract of the same target/method: allowed = checkpoint_sha, timing_pass,
      code.l45/*, AUX code entries; off-task (L5) additionally case.eval, case.l5_workload, eval_sha.
"""
import ast
import glob
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l45 import ROOT, X, L1, DOMAINS, SIZES, FULL, EVAL_FILE, EVAL_SHA, LRS, digest, read, verify_l1  # noqa: E402

AUX = {'monitor_e2.py', 'restore_t4_native.py', 'restore_t4_target.py', 'test_timing.py', 'timing_matrix.py'}   # = L1 AUX
ADAPTER = {'model_staging/qwen3_4b_math_lora_20260906/math_grpo': 'math', 'experiments/dflash_kicad_mechanism_20260908/adapter': 'kicad',
           'experiments/dflash_nanocoder_20260909/adapter': 'nanocoder'}
SMALL = ROOT / 'experiments/dflash_small_scaling_20260916'


def flat(d, prefix=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and k not in ('artifact_sha256',):
            out.update(flat(v, f'{prefix}{k}.'))
        else:
            out[f'{prefix}{k}'] = v
    return out


def l1_fit_module():
    import l4_fit
    return l4_fit, l4_fit.l1_modules()


class Back(ast.NodeTransformer):
    def __init__(self, names):
        self.names = names

    def visit_Name(self, n):
        return ast.copy_location(self.names[n.id](), n) if n.id in self.names else n


def s1():
    l4_fit, l1_fit = l1_fit_module()
    original, l1_tree, ours = l4_fit.transformed_tree(l1_fit)
    dump = lambda t: ast.dump(t, include_attributes=False)   # noqa: E731
    to_l1 = Back({'STEPS': lambda: ast.Constant(512), 'EXAMPLES': lambda: ast.Constant(4096)}).visit(
        l4_fit.transformed_tree(l1_fit)[2])
    to_paper = Back({'STEPS': lambda: ast.Constant(512), 'EXAMPLES': lambda: ast.Constant(4096), 'LR': lambda: ast.Constant(1e-4),
                     'KINDS': lambda: ast.List([ast.Constant(k) for k in l1_fit.PAPER_KINDS], ast.Load())}).visit(
        l4_fit.transformed_tree(l1_fit)[2])
    same_l1, same_paper = dump(to_l1) == dump(l1_tree), dump(to_paper) == dump(original)
    new_names = {n.id for n in ast.walk(ours) if isinstance(n, ast.Name)} - {n.id for n in ast.walk(original) if isinstance(n, ast.Name)}
    print('S1 fit_lora.py: 512 -> STEPS at', l4_fit.STEPS_LINES, '4096 -> EXAMPLES at', l4_fit.EXAMPLES_LINES,
          '(kept 4096 at', l4_fit.KEPT_4096_LINES, ') | back to L1 tree identical:', same_l1, '| back to paper tree identical:', same_paper,
          '| new names', sorted(new_names))
    return same_l1 and same_paper and new_names == {'LR', 'KINDS', 'STEPS', 'EXAMPLES'}


def s2():
    for k in ('common', 'evaluate'):
        sys.modules.pop(k, None)
    import l45_eval
    ok = True
    for t in DOMAINS:
        a = SimpleNamespace(pair=None, size='4b', domain=t, task=None, method='mapped', temperature=0.)
        canon = l45_eval._canonical_case(a)
        for w in DOMAINS:
            l45_eval.WORKLOAD, l45_eval.DOMAIN = w, t
            case = l45_eval.resolve_case(a)
            diff = {k for k in set(case) | set(canon) if case.get(k) != canon.get(k)}
            good = (diff == set()) if w == t else (diff == {'eval', 'l5_workload'} and case['eval'] == EVAL_FILE[w] and case['l5_workload'] == w)
            ok &= good
    print('S2 evaluation wrapper: on-task case = canonical, off-task diff = {eval, l5_workload} for all 9 (target, workload):', ok)
    return ok


def _assign_expr(path, line, target):
    tree = ast.parse(Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and node.lineno == line and any(isinstance(t, ast.Name) and t.id == target for t in node.targets):
            return node.value
    raise AssertionError(f'{target} assignment not found at {path}:{line}')


def s3():
    l4_fit, l1_fit = l1_fit_module()
    _, _, ours = l4_fit.transformed_tree(l1_fit)
    ours_lr = next(n.value for n in ast.walk(ours) if isinstance(n, ast.Assign) and n.lineno == 162
                   and any(isinstance(t, ast.Name) and t.id == 'lr' for t in n.targets))
    small_lr = _assign_expr(SMALL / 'p1/train.py', 71, 'lr')
    f_ours = compile(ast.Expression(ours_lr), 'ours', 'eval'); f_small = compile(ast.Expression(small_lr), 'small', 'eval')
    worker = (SMALL / 'worker.sh').read_text()
    rule = '--epochs 1 --max-steps "$((n/8))"' in worker
    ok = rule
    for n in SIZES + [FULL]:
        T = n // 8
        for k in range(1, T + 1):
            a = eval(f_ours, {'math': math, 'min': min, 'max': max}, dict(LR=1e-4, k=k, STEPS=T))
            b = eval(f_small, {'math': math, 'min': min, 'max': max}, dict(a=SimpleNamespace(lr=1e-4), step=k, total_steps=T))
            ok &= a == b
    # batch iterator: N/4 microbatches per rank, every item once (fit_lora.batches with a CPU stub for torch)
    counts = {n: microbatches(l1_fit, n) for n in SIZES + [FULL]}
    ok &= all(c == (n // 4, n // 4, n) for n, c in counts.items())
    print('S3 schedule identical to the small-data trainer for N in', SIZES + [FULL], 'and every update; worker.sh rule',
          rule, '| microbatches per rank / items visited:', counts, '->', ok)
    return ok


def microbatches(l1_fit, n):
    """Run the unchanged fit_lora.batches() for both ranks on a synthetic N-item manifest with a torch stub."""
    import types
    _, _, tree = __import__('l4_fit').transformed_tree(l1_fit)
    fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'batches')
    seen = []

    class T:
        def __init__(self, *a, **k):
            pass

        def __setitem__(self, key, value):
            pass

        def __getitem__(self, key):
            return self

        def cuda(self):
            return self
    rows = {f'p{i}': {'rows': [dict(group_id=f'id{i}', full_ids=[0] * (10 + i % 7), prompt_token_ids=[0, 0])], 'features': [T()]}
            for i in range(n)}

    def load(path, **kw):
        seen.append(path); return rows[path]
    stub = types.SimpleNamespace(zeros=lambda *a, **k: T(), tensor=lambda *a, **k: T(), long=None, bfloat16=None, load=load)
    items = [dict(id=f'id{i}', path=f'p{i}', row=0, length=10 + i % 7) for i in range(n)]
    g = {'OrderedDict': __import__('collections').OrderedDict, 'random': __import__('random'), 'resolve': lambda p: p}
    exec(compile(ast.fix_missing_locations(ast.Module([fn], [])), 'batches', 'exec'), g)
    saved = sys.modules.get('torch'); sys.modules['torch'] = stub
    try:
        per_rank = [sum(1 for _ in g['batches'](items, 0, r, 12800, 4096)) for r in (0, 1)]
    finally:
        if saved is not None:
            sys.modules['torch'] = saved
        else:
            sys.modules.pop('torch', None)
    return (per_rank[0], per_rank[1], len(set(seen)))


def static():
    verify_l1()
    return all([s1(), s2(), s3()])


def fits(src):
    import audit_fits   # this package's (L1's is loaded inside it as l1_audit_fits)
    assert Path(audit_fits.__file__).resolve().parent == PKG
    l1_audit = audit_fits.l1_audit
    paper = read(L1 / 'data/reference/paper_fit_contracts.json')
    ok = True
    for f in sorted(list(src.glob('preflight/4b_*_n*/summary.json')) + list(src.glob('fits/4b_*_n*/summary.json'))):
        s = read(f); rid = f.parent.name
        d = rid.split('_')[1]; rest = rid.split('_subset', 1)[1].split('_', 1)[1]
        kind, tail = rest.rsplit('_lr', 1); tag, n = tail.rsplit('_n', 1); n = int(n)
        ours = audit_fits.contract(audit_fits.manifest_contract(d, n), kind, tag, s['source_hashes'])
        if digest(ours) != s['contract']:
            print(f'C1 {rid}: RECONSTRUCTION MISMATCH'); ok = False; continue
        l1c = l1_audit.contract(read(L1 / 'validation/s1_receipt.json')['manifests'][f'4b_{d}_subset43'], kind, tag, s['source_hashes'])
        a, b = flat(ours), flat(l1c)
        diff_l1 = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        bad_l1 = [k for k in diff_l1 if k != 'manifest' and not k.startswith('implementation.l45/')]
        ref = paper[f'4b_{d}_subset43_{kind if kind in ("maps_full", "body_r128", "maps_r128") else "body_r128"}']['contract']
        c = flat(ref)
        diff_p = sorted(k for k in set(a) | set(c) if a.get(k) != c.get(k))
        allowed = {'manifest', 'lr'} | ({'kind'} if kind == 'body_r11' else set())   # body_r11 is compared with paper body_r128
        bad_p = [k for k in diff_p if k not in allowed and not (k.startswith('implementation.l1/') or k.startswith('implementation.l45/')
                                                                or k[len('implementation.'):] in AUX)]
        ok &= not bad_l1 and not bad_p
        print(f'C1 {rid:<50} vs L1 (same kind/LR, 4,096 items): {diff_l1} UNEXPECTED={bad_l1 or "none"} | vs paper: '
              f'{[k for k in diff_p if not k.startswith("implementation.")]} UNEXPECTED={bad_p or "none"}')
    return ok


def evals(src):
    refs = {}
    for f in glob.glob(str(X / 'evaluations/*/part0.json')):
        j = json.loads(Path(f).read_text()); c = j['contract']; d = ADAPTER.get(c['case'].get('adapter') or '')
        if d and c['temperature'] == 0 and not j.get('preflight'):
            refs.setdefault((d, c['method']), c)
    ok = True
    for f in sorted(list(src.glob('preflight_eval/*/part0.json')) + list(src.glob('evaluations/*/part0.json'))):
        c = read(f)['contract']; t = ADAPTER[c['case']['adapter']]; w = c['case'].get('l5_workload', t)
        ref = refs[(t, c['method'])]
        a, b = flat(c), flat(ref)
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        allowed = {'checkpoint_sha', 'timing_pass'} | ({'case.eval', 'case.l5_workload', 'eval_sha'} if w != t else set())
        bad = [k for k in diff if k not in allowed and not (k.startswith('code.l45/') or k[len('code.'):] in AUX)]
        if w != t and (c['case']['eval'] != EVAL_FILE[w] or c['eval_sha'] != EVAL_SHA[w]):
            bad.append('off-task prompt file')
        ok &= not bad
        print(f"C2 {t}->{w}/{c['method']} {Path(f).parent.name[:12]}: allowed-diff {[k for k in diff if k in allowed]} UNEXPECTED={bad or 'none'}")
    return ok


def main():
    ok = static()
    if len(sys.argv) > 1:
        src = Path(sys.argv[1])
        ok &= fits(src); ok &= evals(src)
    print('CONTRACTS IDENTICAL TO L1/PAPER EXCEPT THE PRE-REGISTERED VARIABLES' if ok else 'CONTRACT DIFFERENCES FOUND')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
