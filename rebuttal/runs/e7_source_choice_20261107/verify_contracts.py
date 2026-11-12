#!/usr/bin/env python3
"""E7 contract diff against the paper's records (CPU, local).

  python3 -B verify_contracts.py            static part (runs now)
  python3 -B verify_contracts.py <copy>     + every fetched evaluation / fit contract

Static:
  S1 pinned paper files (common_e7.PINS);
  S2 paper_bridge: the inverse transformation of the compiled evaluate.py / collect_missing.py ASTs is identical to the
     original ASTs (only the 'T4' bridge literal and the --pair/--scope choices changed);
  S3 data/configs/T5.json: every target field equals configs/T3.json, every source/bridge field equals configs/T4.json;
  S4 fit wrapper: e7_fit.py rebinds exactly HERE, execution_guard, source_hashes, read (AST of its module body).
Runtime (check_contract, also used by audit_e7 --stage eval*): each E7 evaluation contract vs the paper's T4 greedy
mapped contract of the SAME evaluation file (experiments/paper_expansion_20260919/evaluations/*/part0.json):
  identical: eval / eval_sha, cap, temperature 0, seed, sampling policy, timer, top_p/top_k, precision, attention,
             upstream DFlash sha, engine, library versions, method;
  T5 also identical: draft (Qwen3-4B DFlash), source model, draft_config_sha, bridge_generator_sha, draft/source artifact hashes;
  by design different: pair, target/tokenizer (Llama-3.2-3B, config eadff796...), layers [1,7,13,19,25], warmup
             (warmup.json for both E7 pairs), checkpoint, code.e7/*; T3 additionally draft/source = Llama-3.1-8B DFlash and
             no bridge (bridge_generator_sha None).
  pairwise:  the T3 and T5 contracts of one workload differ only in pair-specific fields (like-for-like harness).
"""
import ast
import glob
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402

COMMON = ['eval', 'eval_sha', 'cap', 'temperature', 'seed', 'sampling_seed_policy', 'timer_contract', 'top_p', 'top_k', 'precision',
          'attention', 'upstream_sha', 'engine', 'versions', 'method']
T5_SAME = ['draft', 'source_model', 'draft_config_sha', 'bridge_generator_sha']
LLAMA3B_CONFIG = E.LLAMA3B_PINS['config.json']
LLAMA8_DRAFT_CONFIG = 'a995f9265c9627628e3205eec41273451c968c18b50af1735a2ec73d3e5b3fa2'


def paper_refs():
    refs = {}
    for f in glob.glob(str(E.EXPANSION / 'evaluations/*/part0.json')):
        d = E.read(f)
        c = d.get('contract')
        if isinstance(c, dict) and c.get('case', {}).get('pair') == 'T4' and c.get('method') == 'mapped' and c.get('temperature') == 0 \
                and d.get('complete') and not d.get('preflight'):
            refs.setdefault(c['case']['eval'], c)
    return refs


def get(c, k):
    return c['case'].get(k) if k in ('eval', 'draft', 'source_model') else c.get(k)


def check_contract(c, refs=None):
    refs = refs or paper_refs()
    pair = c['case']['pair']
    ref = refs.get(c['case']['eval'])
    if ref is None:
        return [f"no paper T4 greedy mapped reference for {c['case']['eval']}"]
    probs = []
    keys = COMMON if c['method'] == 'mapped' else [k for k in COMMON if k != 'method']
    for k in keys:
        if get(c, k) != get(ref, k):
            probs.append(f'{k}: {get(c, k)!r} != paper {get(ref, k)!r}')
    if c['case']['target'] != E.LLAMA3B or c['target_config_sha'] != LLAMA3B_CONFIG or c['case']['layers'] != [1, 7, 13, 19, 25]:
        probs.append('target / layers')
    if c['case']['warmup'] != 'experiments/dflash_phase2_20260913/data/workloads/llama/warmup.json':
        probs.append('warmup')
    if pair == 'T5' and c['method'] == 'mapped':
        for k in T5_SAME:
            if get(c, k) != get(ref, k):
                probs.append(f'T5 {k} differs from the paper T4 contract')
        for path, h in ref['artifact_sha256'].items():
            if '/dflash_qwen3_4b/' in path and c['artifact_sha256'].get(path) != h:
                probs.append(f'T5 artifact {path}')
    if pair == 'T6' and c['method'] == 'mapped':   # Amendment A3: Qwen3-8B DFlash through the same bridge as the paper's T4
        if c['case']['draft'] != 'model_staging/dflash_qwen3_8b/draft' or c['case']['source_model'] != 'model_staging/dflash_qwen3_8b/target' \
                or c['draft_config_sha'] != '9834d608c9ca53d5548b415471ae9e8ebc9aab6cedfc2a7af95b6bd097373102' \
                or c['bridge_generator_sha'] != ref['bridge_generator_sha'] or c['bridge_generator_sha'] is None:
            probs.append('T6 draft / source / bridge')
        for path, h in E.read(HERE / 'data/configs/T6_provenance.json')['model_pins_from_T2'].items():
            if not any(k.endswith(path) and v == h for k, v in c['artifact_sha256'].items()):
                probs.append(f'T6 artifact {path}')
    if pair == 'T3' and c['method'] == 'mapped':
        if c['case']['draft'] != 'model_staging/phase2_llama/llama8-draft' or c['draft_config_sha'] != LLAMA8_DRAFT_CONFIG or c['bridge_generator_sha'] is not None:
            probs.append('T3 draft / bridge')
    for name in ('evaluate.py', 'common.py'):
        if c['code'].get(name) != E.PINS[f'experiments/paper_expansion_20260919/{name}']:
            probs.append(f'code {name}')
    return probs


def pairwise(contracts):
    probs = []
    by = {}
    for c in contracts:
        by.setdefault((c['case']['eval'], c['method'], c['timing_pass'], c['timing_smoke']), {})[c['case']['pair']] = c
    allowed = {'case', 'checkpoint_sha', 'draft_config_sha', 'bridge_generator_sha', 'artifact_sha256', 'code'}
    for key, d in by.items():
        for other in ('T3', 'T5'):   # Amendment A3: T6 vs each E7 pair, same allowed differences
            if 'T6' in d and other in d:
                for k in set(d[other]) | set(d['T6']):
                    if k not in allowed and d[other].get(k) != d['T6'].get(k):
                        probs.append(f'{Path(key[0]).stem}: {other}/T6 differ in {k}')
                for k in ('eval', 'warmup', 'target', 'tokenizer', 'layers'):
                    if d[other]['case'][k] != d['T6']['case'][k]:
                        probs.append(f'{Path(key[0]).stem}: {other}/T6 case.{k}')
        if set(d) >= set(E.PAIRS):
            for k in set(d['T3']) | set(d['T5']):
                if k not in allowed and d['T3'].get(k) != d['T5'].get(k):
                    probs.append(f'{Path(key[0]).stem}: T3/T5 differ in {k}')
            for k in ('eval', 'warmup', 'target', 'tokenizer', 'layers'):
                if d['T3']['case'][k] != d['T5']['case'][k]:
                    probs.append(f'{Path(key[0]).stem}: T3/T5 case.{k}')
    return probs


def static():
    import paper_bridge
    E.verify_pins()
    for name in ('evaluate.py', 'collect_missing.py'):
        src, tree = paper_bridge.transformed(name)
        assert ast.dump(paper_bridge.inverse(name, tree)) == ast.dump(ast.parse(src)), name
    t3, t4, t5 = E.read(E.PHASE2 / 'configs/T3.json'), E.read(E.PHASE2 / 'configs/T4.json'), E.config('T5')
    prov = E.read(HERE / 'data/configs/T5_provenance.json')
    for k, origin in prov['fields'].items():
        if origin == 'configs/T3.json':
            assert t5[k] == t3[k], k
        elif origin == 'configs/T4.json':
            assert t5[k] == t4[k], k
    tree = ast.parse((HERE / 'e7_fit.py').read_text())
    rebound = sorted(t.attr for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
                     if isinstance(t, ast.Attribute) and getattr(t.value, 'id', None) == 'fit_cross')
    assert rebound == ['HERE', 'execution_guard', 'read', 'source_hashes'], rebound
    refs = paper_refs()
    assert all(f'workloads/llama/{t}_confirmation.json' in ' '.join(refs) for t in E.TASKS), sorted(refs)
    return dict(transforms_identity=True, t5_fields=len(prov['fields']), fit_rebinds=rebound, paper_t4_refs=len(refs))


def main():
    s = static()
    print('STATIC_OK', s)
    if len(sys.argv) > 1:
        copy = Path(sys.argv[1])
        refs = paper_refs()
        cs = [E.read(f)['contract'] for d in ('preflight_eval', 'evaluations') for f in sorted((copy / d).glob('*/part0.json'))]
        probs = [f"{c['case']['pair']} {Path(c['case']['eval']).stem} p{c['timing_pass']}: {p}" for c in cs for p in check_contract(c, refs)]
        probs += pairwise(cs)
        print(f'RUNTIME contracts={len(cs)}', 'CONTRACTS IDENTICAL (allowed differences only)' if not probs else 'DIFFERENCES:')
        for p in probs:
            print('  ', p)
        return 1 if probs else 0
    return 0


if __name__ == '__main__':
    sys.exit(main())
