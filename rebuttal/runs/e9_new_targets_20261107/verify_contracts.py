#!/usr/bin/env python3
"""Contract diff against the paper and L1 (CPU, local). Prints every field that differs; fails on any unexpected one.

  python3 verify_contracts.py                      static part (code-level diffs; runs now)
  python3 verify_contracts.py <node package copy>  + identity, collection, fit and evaluation contracts of the run

Static:
  S1  fit_lora.py: paper kinds compile the UNCHANGED text; the optional joint kind changes one node (--kind choices ->
      KINDS) and back-substitution gives an identical AST.
  S2  collect_missing.py: exactly the five audited text substitutions (2 output locations, 2 input locations, the
      --scope choices literal); line count unchanged.
  S3  evaluate.py: one node (--domain choices -> DOMAIN_CHOICES); back-substitution identical.
  S4  dflash_auf32_20260912/common.py: one node (domain list -> DOMAINS); back-substitution identical.
  S5  references: paper fit/evaluation contracts digest-verified; Table 2 source hash recorded.
Run-time (node copy):
  C1  collector identity: wrapper contract for 4b_math == the released E2 key (b71ac776...).
  C2  new-target collection contracts vs the paper E2 math contract: only scope, case, selected, missing_ids and the
      adapter artifact pins differ.
  C3  fit contracts vs the paper's E2 math subset-43 contract of the same kind: only manifest and the wrapper entries
      of implementation (e9/*, never-imported AUX scripts) differ; kind, size, pins, lr, epochs, batch, anchors equal.
  C4  evaluation contracts vs the paper's 4B math contract of the same method: only case.adapter/eval/warmup,
      eval_sha, warmup_sha, the adapter artifact pins, checkpoint_sha, timing_pass and e9/* code entries differ
      (headroom: plus case.e9_headroom and adapter=None).
"""
import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_e9 import DOMAINS, digest, read  # noqa: E402

AUX = {'monitor_e2.py', 'restore_t4_native.py', 'restore_t4_target.py', 'test_timing.py', 'timing_matrix.py'}


def _back(tree, name, values):
    class Back(ast.NodeTransformer):
        def visit_Name(self, n):
            if n.id == name:
                return ast.copy_location(ast.List([ast.Constant(v) for v in values], ast.Load()), n)
            return n
    return Back().visit(tree)


def same(a, b):
    return ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)


def static():
    import e9_fit
    import e9_s1
    import e9_eval
    o, n = e9_fit.fit_tree(False)
    s1a = same(o, n)
    o, n = e9_fit.fit_tree(True)
    s1b = same(o, _back(n, 'KINDS', e9_fit.PAPER_KINDS))
    print('S1 fit_lora.py: paper kinds compile unchanged text:', s1a, '| joint kind back-substituted AST identical:', s1b)
    src = e9_s1.SOURCE.read_text(); sub = e9_s1.substituted_source(src)
    changed = [(a, b) for a, b in zip(src.splitlines(), sub.splitlines()) if a != b]
    print('S2 collect_missing.py: changed lines', len(changed))
    for a, b in changed:
        print('    -', a.strip()[:150]); print('    +', b.strip()[:150])
    s2 = len(changed) == 5 and len(src.splitlines()) == len(sub.splitlines())
    o, n = e9_eval.transformed_tree()
    s3 = same(o, _back(n, 'DOMAIN_CHOICES', e9_eval.PAPER_DOMAIN_CHOICES))
    print('S3 evaluate.py: --domain choices at line', e9_eval.CHOICES_LINE, '-> back-substituted AST identical:', s3)
    o, n = e9_fit.common_tree()
    s4 = same(o, _back(n, 'DOMAINS', e9_fit.PAPER_DOMAINS))
    print('S4 dflash_auf32_20260912/common.py: DOMAIN list at line 13 -> back-substituted AST identical:', s4)
    fits = read(HERE / 'data/reference/paper_fit_contracts.json')
    ev = read(HERE / 'data/reference/paper_eval_contracts.json')['contracts']
    s5 = all(digest(v['contract']) == v['key'] for v in fits.values()) and all(digest(v['contract']) == v['key'] for v in ev.values())
    print('S5 references digest-verified:', s5, f'({len(fits)} fit, {len(ev)} evaluation contracts)')
    return s1a and s1b and s2 and s3 and s4 and s5


def flat(d, prefix=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and k not in ('artifact_sha256', 'artifacts'):
            out.update(flat(v, f'{prefix}{k}.'))
        else:
            out[f'{prefix}{k}'] = v
    return out


def runtime(src):
    import audit_s1
    import audit_fits
    import audit_evals
    ok = True
    ident = src / 's1/identity/collection_4b_math.json'
    if ident.exists():
        j = read(ident); good = j['key'] == audit_s1.PAPER_KEY
        ok &= good; print('C1 collector identity on 4b_math: key == paper released key:', good)
    for d in DOMAINS:
        for f in sorted(src.glob(f's1/*collection/4b_{d}/*/contract.json')):
            diff, problems = audit_s1.check_contract(d, read(f))
            ok &= not problems
            print(f'C2 collection {d} {f.parent.parent.parent.name}: differs from paper in {diff}; problems {problems or "none"}')
    paper_fits = read(HERE / 'data/reference/paper_fit_contracts.json')
    for f in sorted(list(src.glob('preflight/4b_*/summary.json')) + list(src.glob('fits/4b_*/summary.json'))):
        s = read(f); rid = f.parent.name
        dom = rid.split('_')[1]; kind = rid.split('_subset', 1)[1].split('_', 1)[1]
        if dom not in DOMAINS:
            continue                          # identity runs are checked by audit_fits.py against L1
        sub = int(rid.split('_')[2][6:])
        ours = audit_fits.contract(audit_fits.manifest_contract(dom, sub), kind, s['source_hashes'])
        if digest(ours) != s['contract']:
            print(f'C3 {rid}: RECONSTRUCTION MISMATCH'); ok = False; continue
        ref_kind = kind if f'4b_math_subset43_{kind}' in paper_fits else 'maps_full'
        a, b = flat(ours), flat(paper_fits[f'4b_math_subset43_{ref_kind}']['contract'])
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        bad = [k for k in diff if k not in ({'manifest'} | ({'kind'} if ref_kind != kind else set()))
               and not (k.startswith('implementation.e9/') or k[len('implementation.'):] in AUX)]
        ok &= not bad
        print(f"C3 {rid:<40} vs paper math {ref_kind:<10} differs in {[k for k in diff if not k.startswith('implementation.')]}"
              f" + implementation {[k[15:] for k in diff if k.startswith('implementation.')]} UNEXPECTED={bad or 'none'}")
    paper_ev = read(HERE / 'data/reference/paper_eval_contracts.json')['contracts']
    for f in sorted(list(src.glob('preflight_eval/*/part0.json')) + list(src.glob('evaluations/*/part0.json'))):
        c = read(f)['contract']; d = audit_evals.domain_of(c)
        if d not in DOMAINS:
            continue
        ref = paper_ev[f'4b_math/{c["method"]}']['contract']
        a, b = flat(c), flat(ref)
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        allowed = {'case.adapter', 'case.eval', 'case.warmup', 'eval_sha', 'warmup_sha', 'artifact_sha256', 'checkpoint_sha', 'timing_pass',
                   'case.e9_headroom'}
        bad = [k for k in diff if k not in allowed and not (k.startswith('code.e9/') or k[len('code.'):] in AUX)]
        art_ok = c['artifact_sha256'] == (audit_evals.expected_artifacts(d, ref) if c['case'].get('adapter')
                                          else {k: v for k, v in ref['artifact_sha256'].items() if 'math_lora' not in k})
        ok &= not bad and art_ok
        print(f"C4 {d}/{c['method']} {f.parent.name[:12]}: allowed-diff {[k for k in diff if k in allowed]} artifacts_ok={art_ok} UNEXPECTED={bad or 'none'}")
    return ok


def main():
    ok = static()
    if len(sys.argv) > 1:
        ok &= runtime(Path(sys.argv[1]))
    print('CONTRACTS IDENTICAL TO PAPER EXCEPT THE PRE-REGISTERED VARIABLES' if ok else 'CONTRACT DIFFERENCES FOUND')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
