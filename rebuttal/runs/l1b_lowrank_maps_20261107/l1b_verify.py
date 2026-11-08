#!/usr/bin/env python3
"""Contract diff against L1/L45/the paper (CPU, local). Prints every field that differs; fails on any unexpected one.

  python3 -B l1b_verify.py                 static part only (code-level diffs; runs now)
  python3 -B l1b_verify.py <node copy>     + the fit and evaluation contracts of the runs in the copy

Static:
  V1 L1's fit_lora.py transformation (L1 verify_contracts.static(), unchanged): the four 1e-4 literals -> LR and the
     --kind choices -> KINDS; back-substitution gives the paper's AST (+ L1's collection/reference checks).
  V2 L45's transformation on top of L1's (stage 2): 512 -> STEPS, 4096 (lines 94/203) -> EXAMPLES; back-substituting
     STEPS/EXAMPLES/LR/KINDS gives the paper's fit_lora.py AST exactly.
  V3 pca.py: the two 128 literals -> PCA_TOPK; back-substitution gives the paper's AST exactly.
  V4 maps_r384/768 run in experiments/dflash_auf32_20260912/model.py (fit_lora.load_model routes only the literal kind
     'maps_r128' to dflash_five_ba32_20260912): both model.py files have identical ASTs except the VARIANTS list (not
     read on the maps_ path of build()); common.py and objectives.py are byte-identical.
Run-time (node copy):
  C1 fit contracts: reconstructed exactly (digest) and diffed against the contract of the same formula for kind
     maps_full at the same target/subset/(N)/LR in L1 (stage 1) or L45 (stage 2). Allowed: kind, implementation.l1b/*.
  C2 evaluation contracts vs L1's audited template of the same (target, split, method). Allowed: checkpoint_sha,
     timing_pass, code.l1b/l1b_eval.py.
"""
import ast
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1b import ROOT, L1, L45, DOMAINS, digest, read, sha, verify_pins, load_l1, load_l45, parse_run  # noqa: E402

PAPER_KINDS = ['maps_full', 'fusion_delta', 'body_r128', 'joint_auf', 'maps_r128']


def flat(d, prefix=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and k not in ('artifact_sha256',):
            out.update(flat(v, f'{prefix}{k}.'))
        else:
            out[f'{prefix}{k}'] = v
    return out


class Back(ast.NodeTransformer):
    def __init__(self, values):
        self.values = values

    def visit_Name(self, n):
        if n.id in self.values:
            v = self.values[n.id]
            node = ast.List([ast.Constant(k) for k in v], ast.Load()) if isinstance(v, list) else ast.Constant(v)
            return ast.copy_location(node, n)
        return n


def same(a, b):
    return ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)


def static():
    verify_pins(('l1_node', 'l1_local', 'l45_node', 'l45_local'))
    l1_verify = load_l1('verify_contracts', 'l1_verify_contracts')
    v1 = l1_verify.static()
    l4 = load_l45('l4_fit', 'l45_l4_fit')
    l1_fit = l4.l1_modules()
    original, _, new = l4.transformed_tree(l1_fit)
    v2 = same(Back(dict(LR=1e-4, KINDS=PAPER_KINDS, STEPS=512, EXAMPLES=4096)).visit(new), original)
    print('V2 L45 transformation (+L1): back-substituted AST identical to the paper fit_lora.py:', v2)
    import l1b_pca
    o, t = l1b_pca.transformed_tree()
    v3 = same(Back(dict(PCA_TOPK=128)).visit(t), o)
    print('V3 pca.py: PCA_TOPK at lines', l1b_pca.TOPK_LINES, '-> back-substituted AST identical:', v3)
    a32, f32 = ROOT / 'experiments/dflash_auf32_20260912', ROOT / 'experiments/dflash_five_ba32_20260912'

    def strip(path):
        tree = ast.parse(path.read_text())
        tree.body = [s for s in tree.body if not (isinstance(s, ast.Assign) and [getattr(t, 'id', None) for t in s.targets] == ['VARIANTS'])]
        return tree
    v4 = same(strip(a32 / 'model.py'), strip(f32 / 'model.py')) and all(sha(a32 / f) == sha(f32 / f) for f in ('common.py', 'objectives.py'))
    print('V4 auf32 vs five_ba32: model.py identical except VARIANTS, common.py/objectives.py byte-identical:', v4)
    return bool(v1 and v2 and v3 and v4)


def fits(src):
    import l1b_audit_fits as af
    ok = True
    for f in sorted(list(src.glob('preflight/4b_*/summary.json')) + list(src.glob('fits/4b_*/summary.json'))):
        s = read(f); rid = f.parent.name; d, sub, kind, lr, n = parse_run(rid)
        stage = 1 if n is None else 2
        mc = af.manifest_contract(stage, d, sub if stage == 1 else n)
        ours = af.contract(stage, mc, kind, lr, s['source_hashes'])
        if digest(ours) != s['contract']:
            print(f'C1 {rid}: RECONSTRUCTION MISMATCH'); ok = False; continue
        ref = dict(ours, kind='maps_full', implementation={k: v for k, v in ours['implementation'].items() if not k.startswith('l1b/')})
        a, b = flat(ours), flat(ref)
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        bad = [k for k in diff if k != 'kind' and not k.startswith('implementation.l1b/')]
        # the reference is a real released contract when L1 (stage 1) / L45 (stage 2) fitted maps_full at the same LR
        rel = (L1 / 'validation' / f'4b_{d}_subset{sub}_maps_full_lr{lr}_release.json') if stage == 1 else \
              (L45 / 'validation' / f'4b_{d}_subset43_maps_full_lr{lr}_n{n}_release.json')
        real = (digest(ref) == read(rel)['contract']) if rel.exists() else None
        if real is False:
            bad.append('maps_full reference differs from the released contract')
        ok &= not bad
        print(f"C1 {rid:<52} vs {'L1' if stage == 1 else 'L45'} maps_full: differs in {diff}; reference = released contract: "
              f"{real if real is not None else 'n/a (no release at this LR)'} UNEXPECTED={bad or 'none'}")
    return ok


def evals(src):
    tpl = read(L1 / 'validation/eval_templates.json')
    l1_audit = load_l1('audit_evals', 'l1_audit_evals')
    ok = True
    for f in sorted(list(src.glob('preflight_eval/*/part0.json')) + list(src.glob('evaluations/*/part0.json'))):
        c = read(f)['contract']; d = l1_audit.domain_of(c); split = c['case'].get('l1_split', 'test')
        a, b = flat(c), flat(tpl[f'{d}/{split}/{c["method"]}'])
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        bad = [k for k in diff if k not in ('checkpoint_sha', 'timing_pass', 'code.l1b/l1b_eval.py')]
        ok &= not bad
        print(f"C2 {d}/{split}/{c['method']} {f.parent.name[:12]}: differs in {diff} UNEXPECTED={bad or 'none'}")
    return ok


def main():
    ok = static()
    if len(sys.argv) > 1:
        src = Path(sys.argv[1]); ok &= fits(src); ok &= evals(src)
    print('CONTRACTS IDENTICAL TO L1/L45/PAPER EXCEPT THE PRE-REGISTERED VARIABLES' if ok else 'CONTRACT DIFFERENCES FOUND')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
