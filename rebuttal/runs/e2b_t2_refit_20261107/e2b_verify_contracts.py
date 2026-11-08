#!/usr/bin/env python3
"""E2b contract diff against the paper's contracts (CPU only). Adapted from
rebuttal/runs/e2a_fresh_transfer_20261106/verify_contracts.py with T2-specific, explicitly listed references.

  --stage collection  <copy>: preflight_pair_collection/T2/codealpaca/<key>/contract.json vs reference/paper_collection_contract.json
                      (reconstructed and verified against the released key 61575f88...). Required: IDENTICAL.
  --stage fit         <copy>: manifests/T2_matched_codealpaca.json + preflight/<run>/summary.json. Required: manifest identical to
                      the paper manifest except the output root of the feature paths (digest after rebasing 63d6d559...),
                      collection contract 61575f88..., and summary.contract == fit_cross formula (paper sources/config/interfaces).
                      The only difference from the paper fit contract 1f46ba36... is therefore the feature-path root.
  --stage eval        <copy>: every preflight contract vs local paper records of the same harness, pair and method:
     matched   (t2_t4 evaluate_matched.py)   refs: P1 eval_codealpaca.py T2 contracts (a minimal copy of the same harness):
               native 671dfb4d..., mapped dab05821.../1c4781ab.../64f1487a... (NuminaMath fits on the same CodeAlpaca heldout)
               allowed: eval_sha256 (fresh cohort only), checkpoint_sha256 (mapped), 'checkpoint' (key exists only in the P1 copy),
               code_sha256 (P1 copy; the new value must equal the ORIGINAL harness b9c7e39c...)
     canonical (paper_expansion evaluate.py) refs: P1 LiveCodeBench T2 seed-20260922 mapped contracts (passes 0/1/2) and the E2
               native T2 code contracts (local evaluations/); allowed: case.eval + case.fresh_cohort + eval_sha (fresh cohort only),
               checkpoint_sha (mapped), timing_pass, code.* entries of scripts the evaluator never imports.
  Everything else (models and every file hash, layers, drafts, warmup, cap, temperature, seeds, precision, attention, timer
  contract, upstream/bridge/harness code, package versions) must be identical.
Usage: e2b_verify_contracts.py --stage {collection,fit,eval} <fetched package copy>
"""
import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2b_common import (COHORTS, ORIGINAL_HARNESS_SHA, P1, PAPER_COLLECTION_CONTRACT, PAPER_FIT_CONTRACT, PAPER_MANIFEST_DIGEST,  # noqa: E402
                        PKG, ROOT, RUN_ID, digest, field_diff, fit_contract, flat, read, rebase_to_paper, sha)

CRITICAL_CODE = {'code.evaluate.py', 'code.common.py', 'code.bridge_profile.py'}


def collection(src):
    roots = [p for p in (src / 'preflight_pair_collection/T2/codealpaca').glob('*') if p.is_dir()]
    if len(roots) != 1:
        raise SystemExit(f'expected one preflight contract folder, found {len(roots)}')
    new = read(roots[0] / 'contract.json'); ref = read(PKG / 'reference/paper_collection_contract.json')
    diff = field_diff(new, ref['contract'])
    art = sorted(k for k in set(new['artifacts']) | set(ref['contract']['artifacts']) if new['artifacts'].get(k) != ref['contract']['artifacts'].get(k))
    ok = digest(new) == ref['digest'] == PAPER_COLLECTION_CONTRACT and roots[0].name == ref['digest'] and not diff
    print(f'collection contract {digest(new)[:12]} vs paper {ref["digest"][:12]}: '
          + ('IDENTICAL (every field, incl. 23 pinned artifacts and package versions)' if ok else f'DIFFERENT fields={diff} artifacts={art}'))
    for k in diff:
        print(f'   {k}: new={str(flat(new).get(k))[:100]} paper={str(flat(ref["contract"]).get(k))[:100]}')
    return ok


def fit(src):
    m = read(src / 'manifests/T2_matched_codealpaca.json')
    s = read(src / f'preflight/{RUN_ID}/summary.json')
    rebased = digest(rebase_to_paper(m)); recomputed = fit_contract(m)
    roots = sorted({i['target_path'].partition('/pair_collection/')[0] for i in m['items']})
    ok = rebased == PAPER_MANIFEST_DIGEST and m['collection_contract'] == PAPER_COLLECTION_CONTRACT and recomputed == s['contract']
    print(f'manifest rebased digest {rebased[:12]} vs paper {PAPER_MANIFEST_DIGEST[:12]}: {"IDENTICAL" if rebased == PAPER_MANIFEST_DIGEST else "DIFFERENT"}')
    print(f'feature root(s): {roots}  (paper: /tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_t2_t4_20260923)')
    print(f'collection contract in manifest: {m["collection_contract"][:12]} (paper {PAPER_COLLECTION_CONTRACT[:12]})')
    print(f'fit contract {s["contract"][:12]} == fit_cross formula {recomputed[:12]}: {recomputed == s["contract"]}; '
          f'paper fit contract {PAPER_FIT_CONTRACT[:12]} differs only through the feature-path root')
    return ok


def eval_refs():
    refs = {}
    for f in sorted(glob.glob(str(P1 / 'full_raw/p1_code_pairing_20260925/evaluations/*/pass*.json'))):
        c = read(f)['contract']
        if c.get('pair') == 'T2':
            refs.setdefault(('matched', c['method']), []).append((f, c))
    paper_ck = read(PKG / 'reference/paper_fit_reference.json')['paper_checkpoint_sha256']
    for f in sorted(glob.glob(str(P1 / 'full_raw/paper_expansion_20260919/evaluations/*/part0.json'))):
        c = read(f)['contract']
        if c['case'].get('pair') == 'T2' and c['method'] == 'mapped' and c['checkpoint_sha'] == paper_ck:
            refs.setdefault(('canonical', 'mapped'), []).append((f, c))
    for f in sorted(glob.glob(str(ROOT / 'experiments/paper_expansion_20260919/evaluations/*/part0.json'))):
        j = read(f); c = j['contract']
        if (c['case'].get('pair') == 'T2' and c['method'] == 'native' and c['temperature'] == 0 and len(j['rows']) == 128
                and c['case']['eval'].endswith('workloads/qwen/code_confirmation.json')):
            refs.setdefault(('canonical', 'native'), []).append((f, c))
    return refs


def evaluation(src):
    refs = eval_refs(); ok = True
    new = [('canonical', read(f)['contract']) for f in sorted((src / 'preflight_eval').glob('*/part0.json'))]
    new += [('matched', read(f)['contract']) for f in sorted((src / 'preflight_evaluations').glob('*/pass0.json'))]
    if len(new) != 8:
        print(f'expected 8 preflight contracts, found {len(new)}'); ok = False
    for kind, c in new:
        method = c['method']
        if kind == 'matched':
            cohort = next((k for k, v in COHORTS.items() if v['harness'] == 'matched' and sha(ROOT / v['file']) == c['eval_sha256']), None)
        else:
            cohort = next((k for k, v in COHORTS.items() if v['harness'] == 'canonical' and v['file'] == c['case']['eval']), None)
        if cohort is None:
            print(f'{kind} {method}: prompt file is not one of the four pre-registered cohorts'); ok = False; continue
        if kind == 'matched':
            allowed = {'checkpoint', 'code_sha256'} | ({'checkpoint_sha256'} if method == 'mapped' else set()) | \
                      ({'eval_sha256'} if cohort.endswith('fresh') else set())
        else:
            allowed = {'timing_pass'} | ({'checkpoint_sha'} if method == 'mapped' else set()) | \
                      ({'case.eval', 'case.fresh_cohort', 'eval_sha'} if cohort.endswith('fresh') else set())
        cands = refs.get((kind, method), [])
        if not cands:
            print(f'{kind} {method} {cohort}: NO PAPER REFERENCE'); ok = False; continue

        def classify(rc):
            diff = field_diff(c, rc)
            aux = [k for k in diff if k.startswith('code.') and k not in CRITICAL_CODE]
            bad = [k for k in diff if k not in allowed and k not in aux]
            return diff, aux, bad
        f, rc = min(cands, key=lambda x: (len(classify(x[1])[2]), len(classify(x[1])[0])))
        diff, aux, bad = classify(rc)
        if kind == 'matched' and c.get('code_sha256') != ORIGINAL_HARNESS_SHA:
            bad.append('code_sha256 (not the ORIGINAL t2_t4 harness)')
        ok &= not bad
        print(f"{kind:<9} {method:<6} {cohort:<20} vs {Path(f).parent.name[:10]} allowed-diff={[k for k in diff if k in allowed]} "
              f"UNEXPECTED={bad or 'none'}" + (f' aux-scripts-not-imported={len(aux)}' if aux else ''))
        for k in bad:
            print(f'      {k}: new={str(flat(c).get(k))[:90]} paper={str(flat(rc).get(k))[:90]}')
    return ok


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['collection', 'fit', 'eval']); ap.add_argument('src')
    a = ap.parse_args(); src = Path(a.src).resolve()
    ok = dict(collection=collection, fit=fit, eval=evaluation)[a.stage](src)
    print('CONTRACTS IDENTICAL TO PAPER (except the declared identities)' if ok else 'CONTRACT DIFFERENCES FOUND')
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
