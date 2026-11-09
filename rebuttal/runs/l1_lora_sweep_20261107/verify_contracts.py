#!/usr/bin/env python3
"""Contract diff against the paper (CPU, local). Prints every field that differs and fails on any unexpected one.

  python3 verify_contracts.py                      static part only (code-level diffs; runs now)
  python3 verify_contracts.py <node package copy>  + collection, capture, fit and evaluation contracts of the run

Static (no node data needed):
  S1  fit_lora.py: AST of the compiled module vs the original file. Allowed: the four 1e-4 literals -> LR and the
      --kind choices literal -> KINDS. Substituting them back must give an identical AST dump.
  S2  collect_missing.py: the two output-location substitutions only (rollout folder base, runtime-cache base).
  S3  the paper's six E2 manifests, 30 fit contracts and 3 collection contracts reconstruct to their recorded digests.
Run-time (node copy):
  C1  collection contract (generation preflight) vs the paper's E2 preflight contract: only `code` may differ
      (6244de94 -> b4284de4) and the digest must equal the paper's released full key.
  C2  S1 capture contract: artifacts (model/adapter/tokenizer/code pins), case and library versions equal to the
      paper collection contract.
  C3  fit contracts: our reconstructed contract dict (digest-verified against each preflight/fit summary) vs the
      paper's contract dict for the same target, subset 43 and the same kind (closest paper kind for new kinds:
      body_rN -> body_r128, mapsfull_body_r128 -> maps_full). Allowed: manifest (S1 data), lr, kind (new kinds),
      implementation entries l1/* and the auxiliary never-imported scripts listed in AUX. pins/epochs/batch/anchors must
      be identical.
  C4  evaluation contracts vs the paper's 4B evaluation contract of the same target/method. Allowed: checkpoint_sha,
      timing_pass, code[l1/*] and AUX code entries; dev additionally case.eval, case.l1_split, eval_sha.
Amendment A3 (2026-11-08, README): C3 reconstructs original-grid fits with the pre-A3 wrapper hashes and 3e-3 fits with
the current ones (audit_fits.implementation); the allowed diff is unchanged (lr and implementation.l1/*). C4 additionally
allows case.l1_campaign for A3 evaluation contracts (case.l1_campaign == 'a3').
Amendment A5 (2026-11-09, README): C4 allows case.l1_campaign == 'a5' in the same way.
"""
import ast
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l1 import X, DOMAINS, ARMS, JOINT, PAPER_COLLECTION, digest, read  # noqa: E402

# auxiliary E2 scripts that fit_lora.py / evaluate.py never import; their hashes appear in the implementation/code
# maps only because canonical source_hashes() hashes every *.py in the directory
AUX = {'monitor_e2.py', 'restore_t4_native.py', 'restore_t4_target.py', 'test_timing.py', 'timing_matrix.py'}
ADAPTER = {'model_staging/qwen3_4b_math_lora_20260906/math_grpo': 'math', 'experiments/dflash_kicad_mechanism_20260908/adapter': 'kicad',
           'experiments/dflash_nanocoder_20260909/adapter': 'nanocoder'}


def flat(d, prefix=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and k not in ('artifact_sha256',):
            out.update(flat(v, f'{prefix}{k}.'))
        else:
            out[f'{prefix}{k}'] = v
    return out


def static():
    import l1_fit
    import s1_generate
    original, new = l1_fit.transformed_tree()

    class Back(ast.NodeTransformer):
        def visit_Name(self, n):
            if n.id == 'LR':
                return ast.copy_location(ast.Constant(1e-4), n)
            if n.id == 'KINDS':
                return ast.copy_location(ast.List([ast.Constant(k) for k in l1_fit.PAPER_KINDS], ast.Load()), n)
            return n
    back = Back().visit(new)
    same = ast.dump(back, include_attributes=False) == ast.dump(original, include_attributes=False)
    print('S1 fit_lora.py: LR constants at lines', l1_fit.LR_LINES, '+ --kind choices at line', l1_fit.KINDS_LINE,
          '-> back-substituted AST identical:', same)
    src = s1_generate.SOURCE.read_text(); sub = s1_generate.substituted_source(src)
    changed = [(a, b) for a, b in zip(src.splitlines(), sub.splitlines()) if a != b]
    print('S2 collect_missing.py: changed lines', len(changed))
    for a, b in changed:
        print('    -', a.strip()); print('    +', b.strip())
    ok = same and len(changed) == 2 and len(src.splitlines()) == len(sub.splitlines())
    idx = read(HERE / 'data/reference/e2_manifest_index.json'); fits = read(HERE / 'data/reference/paper_fit_contracts.json')
    cc = read(HERE / 'data/reference/paper_collection_contracts.json')
    s3 = all(digest(v['contract']) == v['key'] for v in fits.values()) and all(digest(cc[d]['full_contract']) == PAPER_COLLECTION[d] for d in DOMAINS)
    print('S3 paper references: 6 manifests', sorted(v['contract'][:8] for v in idx.values()), '30 fit contracts + 3 collection contracts digest-verified:', s3)
    return ok and s3


def collection(src):
    ok = True
    for d in ('math', 'nanocoder'):
        for f in sorted(src.glob(f's1/preflight_collection/4b_{d}/*/contract.json')):
            c = read(f); ref = read(HERE / f'data/reference/paper_preflight_{d}.json')['contract']
            diff = sorted(k for k in set(c) | set(ref) if c.get(k) != ref.get(k))
            good = diff == ['code'] and digest(c) == PAPER_COLLECTION[d]
            ok &= good
            print(f'C1 collection {d}: diff vs paper preflight {diff}; key == paper released key: {digest(c) == PAPER_COLLECTION[d]}')
    for d in DOMAINS:
        for f in sorted(src.glob(f's1/preflight_capture/4b_{d}/*/full_contract.json')):
            c = read(f); ref = read(HERE / 'data/reference/paper_collection_contracts.json')[d]['full_contract']
            fields = {k: c[k] == ref[k] for k in ('artifacts', 'case', 'versions', 'response_cap')}
            ok &= all(fields.values())
            print(f'C2 capture {d}: equal to paper collection contract fields {fields}')
    return ok


def fits(src):
    import audit_fits
    paper = read(HERE / 'data/reference/paper_fit_contracts.json'); ok = True
    for f in sorted(list(src.glob('preflight/4b_*/summary.json')) + list(src.glob('fits/4b_*/summary.json'))):
        s = read(f); rid = f.parent.name
        d = rid.split('_')[1]; sub = int(rid.split('_')[2][6:]); kind = rid.split('_subset', 1)[1].split('_', 1)[1].rsplit('_lr', 1)[0]
        lr = rid.rsplit('_lr', 1)[1]
        ours = audit_fits.contract(audit_fits.manifest_contract(src, d, sub), kind, lr, s['source_hashes'])
        if digest(ours) != s['contract']:
            print(f'C3 {rid}: RECONSTRUCTION MISMATCH'); ok = False; continue
        ref_kind = kind if kind in ('maps_full', 'fusion_delta', 'body_r128', 'maps_r128') else ('maps_full' if kind == JOINT else 'body_r128')
        ref = paper[f'4b_{d}_subset43_{ref_kind}']['contract']
        a, b = flat(ours), flat(ref)
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        allowed = {'manifest', 'lr', 'kind'}
        bad = [k for k in diff if k not in allowed and not (k.startswith('implementation.l1/') or k[len('implementation.'):] in AUX)]
        ok &= not bad
        print(f"C3 {rid:<46} vs paper {ref_kind:<12} differs in {[k for k in diff if not k.startswith('implementation.')]}"
              f" + implementation {[k[15:] for k in diff if k.startswith('implementation.')]} UNEXPECTED={bad or 'none'}")
    return ok


def evals(src):
    refs = {}
    for f in glob.glob(str(X / 'evaluations/*/part0.json')):
        j = json.loads(Path(f).read_text()); c = j['contract']; d = ADAPTER.get(c['case'].get('adapter') or '')
        if d and c['temperature'] == 0 and not j.get('preflight'):
            refs.setdefault((d, c['method']), c)
    ok = True
    for f in sorted(list(src.glob('preflight_eval/*/part0.json')) + list(src.glob('evaluations/*/part0.json'))):
        c = read(f)['contract']; d = ADAPTER[c['case']['adapter']]; ref = refs[(d, c['method'])]
        split = c['case'].get('l1_split', 'test')
        a, b = flat(c), flat(ref)
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        allowed = {'checkpoint_sha', 'timing_pass'} | ({'case.eval', 'case.l1_split', 'eval_sha'} if split == 'dev' else set())
        if c['case'].get('l1_campaign') in ('a3', 'a5'):   # Amendment A3; Amendment A5 (same-GPU re-measurement)
            allowed |= {'case.l1_campaign'}; split += '/' + c['case']['l1_campaign']
        bad = [k for k in diff if k not in allowed and not (k.startswith('code.l1/') or k[len('code.'):] in AUX)]
        ok &= not bad
        print(f"C4 {d}/{split}/{c['method']} {Path(f).parent.name[:12]}: allowed-diff {[k for k in diff if k in allowed]} UNEXPECTED={bad or 'none'}")
    return ok


def main():
    ok = static()
    if len(sys.argv) > 1:
        src = Path(sys.argv[1])
        ok &= collection(src); ok &= fits(src); ok &= evals(src)
    print('CONTRACTS IDENTICAL TO PAPER EXCEPT THE PRE-REGISTERED VARIABLES' if ok else 'CONTRACT DIFFERENCES FOUND')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
