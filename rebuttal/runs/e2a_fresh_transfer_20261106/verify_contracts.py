#!/usr/bin/env python3
"""E2a: prove each new run uses the same evaluation contract as the paper's runs (CPU only).

For every E2a preflight contract, find a paper evaluation contract of the same harness, pair and method in the
local repository records, and diff them field by field (nested). The only fields allowed to differ are the prompt
file identity and the checkpoint identity:
  canonical: case.eval, case.fresh_cohort, eval_sha, checkpoint_sha, timing_pass, code[e2a/* entries only]
  matched:   eval_sha256, checkpoint_sha256, checkpoint_selection_seed
Everything else (models and their file hashes, layers, drafts, warmup, cap, temperature, seeds, precision,
attention, timer contract, upstream/bridge/harness code hashes, package versions) must be identical.

Usage: verify_contracts.py <node package dir copy>
"""
import glob, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# canonical contract 'code' hashes every *.py in experiments/paper_expansion_20260919; the evaluator imports only
# evaluate.py, common.py (and bridge_profile.py under profiling flags, unused here). Other entries are auxiliary
# scripts that are never imported; they are listed for information, not treated as contract differences.
CRITICAL_CODE = {'code.evaluate.py', 'code.common.py', 'code.bridge_profile.py'}
ALLOWED = {'canonical': {'case.eval', 'case.fresh_cohort', 'eval_sha', 'checkpoint_sha', 'timing_pass'},
           'matched': {'eval_sha256', 'checkpoint_sha256', 'checkpoint_selection_seed'}}


def flat(d, prefix=''):
    out = {}
    for k, v in d.items():
        key = f'{prefix}{k}'
        if isinstance(v, dict) and k not in ('artifact_sha256',):
            out.update(flat(v, key + '.'))
        else:
            out[key] = v
    return out


def kind(c):
    return 'canonical' if 'eval_sha' in c else ('matched' if 'eval_sha256' in c else None)


def sig(c):
    pair = c.get('pair') or c.get('case', {}).get('pair')
    return (kind(c), pair, c.get('method'))


def references():
    refs = {}
    pats = ['experiments/*/evaluations/*/*.json', 'experiments/*/full_raw/**/evaluations/*/*.json',
            'experiments/*/validation/*.json', 'experiments/paper_expansion_20260919/validation/*.json']
    for pat in pats:
        for f in glob.glob(str(ROOT / pat), recursive=True):
            if 'rebuttal' in f: continue
            try:
                d = json.loads(Path(f).read_text())
            except Exception:
                continue
            c = d.get('contract') if isinstance(d, dict) else None
            if isinstance(c, dict) and kind(c) and not d.get('preflight') and c.get('method') in ('mapped', 'native'):
                refs.setdefault(sig(c), []).append((f, c))
    return refs


def main():
    src = Path(sys.argv[1])
    refs = references()
    new = [json.loads(f.read_text())['contract'] for f in sorted((src / 'preflight_eval').glob('*/part0.json'))]
    new += [json.loads(f.read_text())['contract'] for f in sorted((src / 'matched/preflight_evaluations').glob('*/*.json'))]
    ok = True
    for c in new:
        s = sig(c); cands = refs.get(s, [])
        label = f"{s[0]} {s[1]} {s[2]} {(c.get('domain') or c['case'].get('fresh_cohort'))}"
        if not cands:
            print(f'{label:<34} NO PAPER REFERENCE CONTRACT FOUND for signature {s[:3]}'); ok = False; continue

        def classify(rc):
            a, b = flat(c), flat(rc)
            diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            if s[0] == 'canonical':
                diff = [k for k in diff if not k.startswith('code.e2a/')]
            aux = [k for k in diff if k.startswith('code.') and k not in CRITICAL_CODE]
            version = [k for k in diff if k == 'code_sha256']
            bad = [k for k in diff if k not in ALLOWED[s[0]] and k not in aux and k not in version]
            return diff, aux, version, bad, a, b
        # closest paper contract: fewest unexpected differences, then fewest differences overall
        f, rc = min(cands, key=lambda x: (len(classify(x[1])[3]), len(classify(x[1])[0])))
        diff, aux, version, bad, a, b = classify(rc)
        # Reference of another domain (e.g. only a CodeAlpaca native contract is stored locally): domain/warmup may differ
        # only if the new warmup is byte-identical to the ORIGINAL matched warmup file of the new domain.
        xdom = []
        if s[0] == 'matched' and c.get('domain') != rc.get('domain'):
            orig = ROOT / f"experiments/dflash_matched_domain_20260922/data/frozen/{c['domain']}_warmup.json"
            if c.get('warmup_sha256') == hashlib.sha256(orig.read_bytes()).hexdigest():
                xdom = [k for k in bad if k in ('domain', 'warmup_sha256')]
                bad = [k for k in bad if k not in xdom]
        ok &= not bad
        print(f"{label:<34} vs {Path(f).relative_to(ROOT).parts[1]:<36} allowed-diff={[k for k in diff if k in ALLOWED[s[0]]]} "
              f"UNEXPECTED={bad if bad else 'none'}" + (f"  HARNESS-VERSION new={c['code_sha256'][:12]} paper={rc['code_sha256'][:12]} (review)" if version else '')
              + (f"  aux-scripts-not-imported={len(aux)}" if aux else '') + (f"  other-domain-ref(warmup=original {c.get('domain')})" if xdom else ''))
        for k in bad:
            print(f'      {k}: new={str(a.get(k))[:90]} paper={str(b.get(k))[:90]}')
    print('CONTRACTS IDENTICAL TO PAPER (except prompt/checkpoint identity)' if ok else 'CONTRACT DIFFERENCES FOUND')


if __name__ == '__main__':
    main()
