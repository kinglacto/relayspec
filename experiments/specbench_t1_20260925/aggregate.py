#!/usr/bin/env python3
"""Summarize the Spec-Bench T1 full runs (CPU only).

Usage: aggregate.py <evaluations dir fetched from node08>
       (= /scratch/node08/yashas.kotre/spec_decode/experiments/specbench_t1_20260925/evaluations)
Each <key>/part0.json (one 128-row shard of one arm and pass) is matched to its arm by method + checkpoint sha,
to its shard by case.eval and to its pass by timing_pass.  A pass counts only when all four shards are complete.
Pad rows ('#pad', copies of questions from the next shard) are excluded from every metric and used only for
the determinism check.  Metrics follow experiments/fresh_cohort_20260925/aggregate.py:
  mean_tps    mean over the 480 questions of returned tokens / request seconds (per-request TPS)
  pooled_tps  sum tokens / sum seconds
  tau         pooled acceptance length = sum(acceptance_lengths) / number of verification steps (incl. bonus)
per pass, then mean and sample SD over passes; overall and per category group (mt_bench, translation,
summarization, qa, math_reasoning, rag).  x_native / x_ar = pass-averaged mean_tps over the pass-averaged
native / AR mean_tps (same category).  Fit families (math_fits, chat_fits): mean and sample SD across the three
fits of each fit's pass-averaged value.  Output equality: pass-0 greedy outputs of each arm vs native (and native
vs AR), exact and as prefixes, overall and per category; cross-pass and pad determinism.  Writes summary.json.
"""
import collections, json, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GROUPS = ['mt_bench', 'translation', 'summarization', 'qa', 'math_reasoning', 'rag']
plan = json.loads((HERE / 'plan.json').read_text())
sel = json.loads((HERE / 'cohort_selection.json').read_text())
cohort = {r['id']: r for r in json.loads((ROOT / sel['cohort']).read_text())}
shard_of = {p: i for i, p in enumerate(sel['shards'])}

raw = collections.defaultdict(dict)  # (arm, pass) -> shard -> rows
for f in sorted(Path(sys.argv[1]).glob('*/part0.json')):
    j = json.loads(f.read_text()); c = j['contract']
    if not j.get('complete') or len(j['rows']) != 128 or j.get('preflight'): continue
    shard = shard_of.get(c['case']['eval'])
    if shard is None: continue
    arm = next((p['arm'] for p in plan if p['method'] == c['method'] and
                (p['method'] != 'mapped' or c['checkpoint_sha'] == p['checkpoint_sha256'])), None)
    if arm is None: continue
    raw[(arm, c['timing_pass'])][shard] = dict(rows=j['rows'], job_id=j.get('job_id'), gpu=j.get('gpu_name'))

runs = {}  # (arm, pass) -> {id: row} (real rows only), plus pads
pads = {}
for (arm, r), shards in raw.items():
    if len(shards) != len(sel['shards']): continue
    rows = [x for s in shards.values() for x in s['rows']]
    runs[(arm, r)] = {x['id']: x for x in rows if '#pad' not in x['id']}
    pads[(arm, r)] = {x['id']: x for x in rows if '#pad' in x['id']}
    assert set(runs[(arm, r)]) == set(cohort), f'{arm} pass {r}: rows differ from the cohort'


def metrics(rows):
    acc = [a for x in rows for a in (x['acceptance_lengths'] or [])]
    return dict(n=len(rows), mean_tps=statistics.mean(len(x['output_ids']) / x['seconds'] for x in rows),
                pooled_tps=sum(len(x['output_ids']) for x in rows) / sum(x['seconds'] for x in rows),
                tau=(sum(acc) / len(acc)) if acc else None, output_tokens=sum(len(x['output_ids']) for x in rows),
                mean_output_tokens=statistics.mean(len(x['output_ids']) for x in rows),
                hit_cap=sum(x['finish_reason'] == 'length' for x in rows), seconds=sum(x['seconds'] for x in rows))


def by_cat(rows_by_id):
    out = {'overall': metrics(list(rows_by_id.values()))}
    for g in GROUPS: out[g] = metrics([x for i, x in rows_by_id.items() if cohort[i]['category'] == g])
    return out


def ms(v):
    v = [x for x in v if x is not None]
    return (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0) if v else (None, None)


per_pass = {k: by_cat(v) for k, v in runs.items()}
arms = {}
for p in plan:
    passes = sorted(r for (a, r) in runs if a == p['arm'])
    cell = dict(arm=p['arm'], family=p['family'], passes_complete=passes, passes_expected=p['passes'], scopes={})
    for scope in ['overall'] + GROUPS:
        vals = [per_pass[(p['arm'], r)][scope] for r in passes]
        m, sd = ms([v['mean_tps'] for v in vals]); t, tsd = ms([v['tau'] for v in vals]); pt, _ = ms([v['pooled_tps'] for v in vals])
        cell['scopes'][scope] = dict(mean_tps=m, mean_tps_sd_passes=sd, pooled_tps=pt, tau=t, tau_sd_passes=tsd,
                                     mean_output_tokens=vals[0]['mean_output_tokens'] if vals else None,
                                     hit_cap=vals[0]['hit_cap'] if vals else None)
    arms[p['arm']] = cell
for cell in arms.values():
    for scope, s in cell['scopes'].items():
        nat = arms.get('native', {}).get('scopes', {}).get(scope, {}).get('mean_tps')
        ar = arms.get('ar', {}).get('scopes', {}).get(scope, {}).get('mean_tps')
        s['x_native'] = s['mean_tps'] / nat if s['mean_tps'] and nat else None
        s['x_ar'] = s['mean_tps'] / ar if s['mean_tps'] and ar else None

families = {}
for fam in ['math_fits', 'chat_fits']:
    members = [p['arm'] for p in plan if p['family'] == fam]
    complete = [m for m in members if arms[m]['scopes']['overall']['mean_tps'] is not None]
    families[fam] = dict(members=members, complete=complete, scopes={})
    for scope in ['overall'] + GROUPS:
        d = {}
        for k in ['mean_tps', 'tau', 'x_native', 'x_ar']:
            m, sd = ms([arms[a]['scopes'][scope][k] for a in complete])
            d[k] = m; d[k + '_sd_fits'] = sd
        families[fam]['scopes'][scope] = d


def equality(arm, ref, r=0):
    A, B = runs.get((arm, r)), runs.get((ref, r))
    if not A or not B: return None
    out = {}
    for scope in ['overall'] + GROUPS:
        ids = [i for i in cohort if scope == 'overall' or cohort[i]['category'] == scope]
        ex = sum(A[i]['output_ids'] == B[i]['output_ids'] for i in ids)
        pre = sum(A[i]['output_ids'][:len(B[i]['output_ids'])] == B[i]['output_ids'][:len(A[i]['output_ids'])] for i in ids)
        out[scope] = dict(n=len(ids), exact=ex, prefix=pre)
    return out


eq = {p['arm']: equality(p['arm'], 'native') for p in plan if p['arm'] not in ('native', 'ar')}
eq['native_vs_ar'] = equality('native', 'ar')
determinism = {}
for (arm, r), P in pads.items():
    R = runs[(arm, r)]
    determinism.setdefault(arm, {})[r] = dict(pads=len(P), pad_equal=sum(x['output_ids'] == R[x['id'].replace('#pad', '')]['output_ids'] for x in P.values()))
for p in plan:
    passes = sorted(r for (a, r) in runs if a == p['arm'])
    if len(passes) > 1:
        base = runs[(p['arm'], passes[0])]
        determinism.setdefault(p['arm'], {})['cross_pass_equal'] = {
            r: sum(runs[(p['arm'], r)][i]['output_ids'] == base[i]['output_ids'] for i in cohort) for r in passes[1:]}

summary = dict(arms=arms, families=families, output_equality_pass0=eq, determinism=determinism,
               per_pass={f'{a}/p{r}': v for (a, r), v in per_pass.items()},
               jobs={f'{a}/p{r}': {k: dict(job_id=v['job_id'], gpu=v['gpu']) for k, v in raw[(a, r)].items()} for (a, r) in raw})
(HERE / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')

f = lambda v, d=2: '-' if v is None else f'{v:.{d}f}'
print(f"{'arm':<24}{'passes':>7}  {'TPS':>14}  {'tau':>6}  {'xNative':>8}  {'xAR':>6}  eq/native(pass0)")
for a, c in arms.items():
    s = c['scopes']['overall']; e = (eq.get(a) or {}).get('overall')
    print(f"{a:<24}{len(c['passes_complete'])}/{len(c['passes_expected']):<5}  {f(s['mean_tps'])}±{f(s['mean_tps_sd_passes'])}"
          f"  {f(s['tau'])}  {f(s['x_native'], 4)}  {f(s['x_ar'], 3)}  {'' if not e else str(e['exact']) + '/' + str(e['n'])}")
print('\nper category mean TPS (x_native):')
print(f"{'arm':<24}" + ''.join(f'{g:>18}' for g in GROUPS))
for a, c in arms.items():
    print(f'{a:<24}' + ''.join(f"{f(c['scopes'][g]['mean_tps'], 1):>9} ({f(c['scopes'][g]['x_native'], 3)})" for g in GROUPS))
for fam, d in families.items():
    s = d['scopes']['overall']
    print(f"\n{fam} ({len(d['complete'])}/3 fits): TPS {f(s['mean_tps'])}±{f(s['mean_tps_sd_fits'])} (SD across fits), "
          f"tau {f(s['tau'])}±{f(s['tau_sd_fits'])}, x_native {f(s['x_native'], 4)}±{f(s['x_native_sd_fits'], 4)}, "
          f"x_AR {f(s['x_ar'], 3)}±{f(s['x_ar_sd_fits'], 3)}")
    print('  per category x_native: ' + ', '.join(f"{g} {f(d['scopes'][g]['x_native'], 3)}±{f(d['scopes'][g]['x_native_sd_fits'], 3)}" for g in GROUPS))
print('\nnative vs AR (pass 0):', (eq.get('native_vs_ar') or {}).get('overall'))
print('determinism:', json.dumps(determinism))
