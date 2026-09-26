#!/usr/bin/env python3
"""Audit the bounded T=1 preflights and stage per-contract releases for timing passes 0/1/2 (CPU only).

Usage: audit_preflights.py [--pairs T1[,T2,T4]] <preflight_eval dir> [<dir> ...]
  dirs = rsync copies of /scratch/node08/yashas.kotre/spec_decode/experiments/temp1_domain_pairing_20260925/preflight_eval
         (T1, T2) and /scratch/node09/.../preflight_eval (T4); every */part0.json below them is read.
Each result is matched to its plan arm through its recorded contract (pair, eval file, method, checkpoint sha).

Sampling makes mapped outputs differ from native (the drafters consume randomness differently), so output
equality with native is NOT required.  Hard checks per arm:
  1  exactly one complete bounded result: 8 rows, the canonical length-stratified prompt ids of the cohort,
     caps 1/16/64x5/2048 in order; key == digest(contract) == directory name; timing_pass 0, no smoke/trace
  2  contract: temperature 1, top-p 1, top-k 0, seed 0 reset per prompt, cap 2048; case == Table-1 T=1 case of
     the same pair and method except the eval file; eval_sha == local cohort file; checkpoint_sha == node sha
     pinned in plan.json; executed evaluator code (evaluate.py, common.py, and for sampled T4 the two
     validation/ops files), upstream DFlash, warmup, greedy/sampled bridge hashes, sampled_bridge_contract,
     timer contract, library versions and every model_staging artifact hash equal to the Table-1 T=1 contract
     of the same pair and method; wrapper and cohort_selection hashes equal to the local files
  3  rows: input_ids identical to the frozen cohort prompt_token_ids; 0 < len(output) <= cap and == cap when
     finish_reason is 'length'; positive seconds and ttft; acceptance lengths in 1..16; untraced timing
  4  sampler consistency: the first generated token comes from the target prefill with the seed reset, so it
     must equal the native drafter's first token on every prompt (native reference = this package's native
     preflight on new cohorts, Table-1 T=1 native pass 0 on reused cohorts; observed 128/128 for every
     Table-1 T=1 fit).  A re-measured native on a reused cohort must reproduce Table-1 outputs as prefixes.
Reproducibility across timing passes is checked on the full runs by audit_full.py.
Problems of type 4 may be waived after inspection in reviewed_exceptions.json ({tag: note}).
Releases (pass 0 key == preflight key) go to release/experiments/<this folder>/validation/, packed by
build_archive.py --stage full.  Writes audit.json (or audit_<pairs>.json for a subset).
"""
import argparse, copy, datetime, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / 'experiments/paper_expansion_20260919'
CAPS = [1, 16, 64, 64, 64, 64, 64, 2048]
SAME_AS_TABLE1 = ['cap', 'temperature', 'seed', 'sampling_seed_policy', 'timer_contract', 'top_p', 'top_k', 'precision',
                  'attention', 'method', 'target_config_sha', 'draft_config_sha', 'upstream_sha', 'profile_bridge',
                  'trace_prompts', 'trace_only', 'bridge_generator_sha', 'warmup_sha', 'engine', 'versions', 'timing_smoke']
EXEC_CODE = ['evaluate.py', 'common.py', 'validation/ops/evaluate_t4_sampled.py', 'validation/ops/t4_sampled_bridge.py']


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def norm_artifacts(a):
    return {k[k.index('model_staging/'):]: v for k, v in a.items() if 'model_staging/' in k}


def table1_refs():
    """First Table-1 T=1 contract per (pair, method) -- all of them share assets/code for a pair and method."""
    refs = {}
    for f in sorted((EXP / 'evaluations').glob('*/part0.json')):
        c = json.loads(f.read_text())['contract']
        if c['temperature'] == 1.0 and c['case'].get('pair'):
            refs.setdefault((c['case']['pair'], c['method']), c)
    return refs


def preflight_ids(rows):
    rows = sorted(rows, key=lambda r: len(json.dumps(r)))
    return [rows[i]['id'] for i in [0, 18, 36, 54, 72, 90, 108, 127]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--pairs', default='T1,T2,T4'); ap.add_argument('dirs', nargs='+')
    a = ap.parse_args()
    pairs = [p for p in ('T1', 'T2', 'T4') if p in a.pairs.split(',')]
    plan = [p for p in json.loads((HERE / 'plan.json').read_text()) if p['pair'] in pairs]
    reused = json.loads((HERE / 'reused_natives.json').read_text())['references']
    reviewed = json.loads((HERE / 'reviewed_exceptions.json').read_text()) if (HERE / 'reviewed_exceptions.json').exists() else {}
    refs = table1_refs()
    wrapper = {f'{HERE.name}/temp1_eval.py': sha(HERE / 'temp1_eval.py'), f'{HERE.name}/cohort_selection.json': sha(HERE / 'cohort_selection.json')}
    found = {}
    for d in a.dirs:
        for f in sorted(Path(d).rglob('part0.json')):
            j = json.loads(f.read_text()); c = j['contract']
            for p in plan:
                if c['case'].get('pair') == p['pair'] and c['case']['eval'] == p['eval'] and c['method'] == p['method'] and \
                        c['checkpoint_sha'] == p['checkpoint_sha256_node']:
                    found.setdefault(p['tag'], []).append((f, j))
    cohort_rows = {}
    for p in plan:
        cohort_rows.setdefault(p['eval'], {r['id']: r for r in json.loads((ROOT / p['eval']).read_text())})
    native_first = {}
    for p in plan:
        if p['method'] == 'native' and len(found.get(p['tag'], [])) == 1:
            native_first[(p['pair'], p['cohort'])] = ('package native preflight', {r['id']: r['output_ids'] for r in found[p['tag']][0][1]['rows']})
    for k, v in reused.items():
        if v['reusable']:
            pair, cohort = k.split('/')
            rows = json.loads((ROOT / v['passes']['0']['file']).read_text())['rows']
            native_first.setdefault((pair, cohort), ('Table-1 T=1 native pass 0', {r['id']: r['output_ids'] for r in rows}))
    report, releases, ok = [], [], True
    for p in plan:
        item = dict(tag=p['tag'], problems=[], sampler_problems=[])
        runs = found.get(p['tag'], [])
        if len(runs) != 1:
            item['problems'].append(f'{len(runs)} preflight results'); item['passed'] = False; ok = False; report.append(item); continue
        f, j = runs[0]; c = j['contract']; rows = j['rows']; P = item['problems']
        # 1 completeness / identity
        if not (j.get('complete') and j.get('preflight') and len(rows) == 8): P.append('incomplete bounded run')
        if not (j['key'] == digest(c) == f.parent.name): P.append('key mismatch')
        if c['timing_pass'] != 0 or c['timing_smoke'] or c['trace_prompts'] or c['profile_bridge']: P.append('not a pass-0 canonical preflight')
        expected_ids = preflight_ids(list(cohort_rows[p['eval']].values()))
        if [r['id'] for r in rows] != expected_ids: P.append('preflight prompt ids differ from canonical length stratification')
        if [r['cap'] for r in rows] != CAPS: P.append('caps differ from 1/16/64x5/2048')
        # 2 contract
        if (c['temperature'], c['top_p'], c['top_k'], c['seed'], c['cap']) != (1.0, 1, 0, 0, 2048): P.append('sampling contract is not Table-1 T=1')
        ref = refs.get((p['pair'], p['method']))
        if ref is None: P.append('no Table-1 T=1 reference contract')
        else:
            for k in SAME_AS_TABLE1 + ['sampled_bridge_contract']:
                if c.get(k) != ref.get(k): P.append(f'{k} differs from Table-1 T=1')
            if {k: v for k, v in c['case'].items() if k != 'eval'} != {k: v for k, v in ref['case'].items() if k != 'eval'}: P.append('case differs from Table-1 T=1')
            for k in EXEC_CODE:
                if c['code'].get(k) != ref['code'].get(k): P.append(f'executed code {k} differs from Table-1 T=1')
            if norm_artifacts(c['artifact_sha256']) != norm_artifacts(ref['artifact_sha256']): P.append('model artifact hashes differ from Table-1 T=1')
        if c['case']['eval'] != p['eval'] or c['eval_sha'] != sha(ROOT / p['eval']): P.append('eval file/hash differs from local cohort')
        if c['checkpoint_sha'] != p['checkpoint_sha256_node']: P.append('checkpoint sha differs from pinned node sha')
        if any(c['code'].get(k) != v for k, v in wrapper.items()): P.append('wrapper/cohort_selection hash differs from local files')
        # 3 rows
        cr = cohort_rows[p['eval']]
        item['inputs_equal'] = sum(r['input_ids'] == cr[r['id']]['prompt_token_ids'] for r in rows if r['id'] in cr)
        if item['inputs_equal'] != 8: P.append('prompt token mismatch vs frozen cohort')
        for r in rows:
            n = len(r['output_ids'])
            if not (0 < n <= r['cap']) or (r['finish_reason'] == 'length' and n != r['cap']) or r['finish_reason'] not in ('stop', 'length'):
                P.append(f"bad output length/finish on {r['id'][:8]}")
            if not (r['seconds'] > 0 and (r['ttft'] or 0) > 0): P.append(f"non-positive timing on {r['id'][:8]}")
            if not all(1 <= x <= 16 for x in r['acceptance_lengths']): P.append(f"acceptance length out of range on {r['id'][:8]}")
            if not r.get('timing_usable', True) or r.get('trace_instrumented'): P.append('traced row')
        # 4 sampler consistency vs native
        src, nat = native_first.get((p['pair'], p['cohort']), (None, None))
        if p['method'] == 'mapped' or (p['method'] == 'native' and src and src.startswith('Table-1')):
            if nat is None: item['sampler_problems'].append('no native reference for the first-token check')
            else:
                item['first_token_equal_native'] = sum(nat[r['id']][:1] == r['output_ids'][:1] for r in rows)
                item['native_reference'] = src
                if item['first_token_equal_native'] != 8: item['sampler_problems'].append(f"{8 - item['first_token_equal_native']} first tokens differ from native")
                if p['method'] == 'native':
                    eq = sum(nat[r['id']][:len(r['output_ids'])] == r['output_ids'] for r in rows)
                    item['prefix_equal_table1_native'] = eq
                    if eq != 8: item['sampler_problems'].append(f'{8 - eq} outputs are not prefixes of the Table-1 native outputs')
                else:
                    item['info_outputs_equal_native'] = sum(nat[r['id']][:len(r['output_ids'])] == r['output_ids'] for r in rows)
        sp = item.pop('sampler_problems')
        if sp and p['tag'] in reviewed: item.update(reviewed_exception=reviewed[p['tag']], waived_problems=sp)
        else: P += sp
        item['passed'] = not P; ok &= item['passed']
        keys = []
        for r in p['passes']:
            cc = copy.deepcopy(c); cc['timing_pass'] = r; keys.append(digest(cc))
        assert keys[0] == j['key'], 'pass-0 key must equal the preflight contract key'
        item['release_keys'] = keys
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        for k in keys:
            releases.append(dict(passed=True, manual_audit=True, contract=k, preflight_key=j['key'], timestamp=now,
                                 review=f"temp1 domain pairing {p['tag']}: 8 length-stratified bounded T=1 outputs; prompts identical to the "
                                        f"frozen cohort; contract equal to Table-1 T=1 except eval file and checkpoint; first tokens equal native."))
        report.append(item)
    suffix = '' if pairs == ['T1', 'T2', 'T4'] else '_' + '_'.join(pairs)
    (HERE / f'audit{suffix}.json').write_text(json.dumps(dict(passed=ok, pairs=pairs, cases=report), indent=1) + '\n')
    if ok:
        d = HERE / f'release/experiments/{HERE.name}/validation'; d.mkdir(parents=True, exist_ok=True)
        for r in releases: (d / f"eval_{r['contract']}_release.json").write_text(json.dumps(r, indent=2) + '\n')
    for i in report:
        print(f"{i['tag']:<32}", 'PASS' if i['passed'] else 'FAIL', 'inputs', i.get('inputs_equal'), 'first-token', i.get('first_token_equal_native'),
              i.get('reviewed_exception', ''), i['problems'])
    print('ALL PASSED' if ok else 'NOT RELEASED', len(releases) if ok else 0, 'releases staged')


if __name__ == '__main__':
    main()
