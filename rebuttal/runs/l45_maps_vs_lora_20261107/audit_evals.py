#!/usr/bin/env python3
"""L4/L5 evaluation gates (CPU, local): audit the 18 bounded evaluation preflights, then derive and stage releases.

  python3 audit_evals.py --stage preflight <node package copy>   -> audit/eval_preflight_audit.json + validation/eval_templates.json
  python3 audit_evals.py --stage l4 <node package copy> [--o1]   -> L4 releases (fits_index of the copy) + validation/l4_eval_plan.json
  python3 audit_evals.py --stage l5                              -> L5 releases (validation/l1_binding.json) + validation/l5_eval_plan.json

A canonical evaluation contract has no preflight flag, so a full run's contract is the audited bounded-preflight
contract of the same (target, workload, method) with only checkpoint_sha and timing_pass replaced (L1/E2a practice).
Per cell (target t, workload w, method) the preflight must satisfy ALL of:
  complete bounded run (8 length-stratified prompts), timing pass 0, positive timings;
  case = the paper's case of target t (on-task), or that case with exactly 'eval' = the Table-2 file of w and
  'l5_workload' = w added (off-task); eval_sha = the paper's eval_sha of w;
  prompt token IDs equal to the input_ids of the paper's own Table-2 evaluation records of WORKLOAD w (render_offtask.py
  shows all 128 are identical for every (t, w));
  cap, temperature, seed, sampler, timer, precision, attention, config/upstream hashes, warmup, artifact hashes (target,
  draft, adapter, tokenizer) and library versions identical to the paper's 4B contract of target t; evaluator code
  (evaluate.py, common.py) identical; code map = canonical + l45/l45_eval.py (no l1/* entries);
  mapped: checkpoint_sha = L1's audited fit-preflight export of t (as in L1's own evaluation preflight);
  and the whole contract equal to the PREDICTION built from L1's audited test template of target t (L1
  validation/eval_templates.json) by swapping the code-map wrapper entries (and, off-task, eval/l5_workload/eval_sha).
The preflight also records the longest prompt's output length; an off-task cell whose longest prompt reaches the
2,048-token cap gets a 60-minute limit instead of 20 (rendering rule only; no effect on results).
"""
import argparse
import copy
import datetime
import glob
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l45 import (L1, X, DOMAINS, SIZES, PRIMARY, O1, L5_KINDS, L5_CELLS, EVAL_FILE, EVAL_SHA, NATIVE_PASSES,  # noqa: E402
                        digest, read, sha, write, verify_l1, binding)

ADAPTER = {'model_staging/qwen3_4b_math_lora_20260906/math_grpo': 'math', 'experiments/dflash_kicad_mechanism_20260908/adapter': 'kicad',
           'experiments/dflash_nanocoder_20260909/adapter': 'nanocoder'}
SAME = ['cap', 'temperature', 'seed', 'sampling_seed_policy', 'timing_smoke', 'timer_contract', 'top_p', 'top_k', 'precision',
        'attention', 'target_config_sha', 'draft_config_sha', 'upstream_sha', 'profile_bridge', 'trace_prompts', 'trace_only',
        'bridge_generator_sha', 'warmup_sha', 'engine', 'artifact_sha256', 'versions']   # = L1 audit_evals.SAME
CRITICAL = ['evaluate.py', 'common.py']
CELLS = [(t, t) for t in DOMAINS] + L5_CELLS
LONG_LIMIT = 60


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def paper_refs():
    """(target, method) -> (contract, {id: input_ids}) of the paper's own greedy 128-prompt Qwen3-4B records."""
    refs = {}
    for f in sorted(glob.glob(str(X / 'evaluations/*/part0.json'))):
        j = json.loads(Path(f).read_text()); c = j['contract']
        d = ADAPTER.get(c['case'].get('adapter') or '')
        if d and c['temperature'] == 0 and not j.get('preflight') and len(j['rows']) == 128 and c['method'] in ('native', 'mapped'):
            refs.setdefault((d, c['method']), (c, {r['id']: r['input_ids'] for r in j['rows']}, Path(f).parent.name))
    return refs


def predicted(t, w, method):
    """L1's audited test template of target t with the wrapper code entries swapped (and the off-task substitutions)."""
    c = copy.deepcopy(read(L1 / 'validation/eval_templates.json')[f'{t}/test/{method}'])
    c['code'] = {k: v for k, v in c['code'].items() if not k.startswith('l1/')}
    c['code']['l45/l45_eval.py'] = sha(PKG / 'l45_eval.py')
    if w != t:
        c['case']['eval'] = EVAL_FILE[w]; c['case']['l5_workload'] = w; c['eval_sha'] = EVAL_SHA[w]
    return c


def cell_of(c):
    t = ADAPTER[c['case']['adapter']]
    return t, c['case'].get('l5_workload', t)


def release(key, review):
    write(PKG / 'validation' / f'eval_{key}_release.json', dict(passed=True, manual_audit=True, contract=key, timestamp=now(), review=review))


def preflight(src):
    verify_l1()
    refs = paper_refs()
    l1_templates = read(L1 / 'validation/eval_templates.json')
    found = {}
    for f in sorted(src.glob('preflight_eval/*/part0.json')):
        j = read(f); c = j['contract']
        found.setdefault(cell_of(c) + (c['method'],), []).append(j)
    report, ok, templates = [], True, {}
    for t, w in CELLS:
        for method in ('native', 'mapped'):
            item = dict(cell=f'{t}->{w}/{method}', study='L4' if t == w else 'L5', problems=[])
            runs = found.get((t, w, method), [])
            if len(runs) != 1:
                item['problems'].append(f'{len(runs)} preflights'); ok = False; report.append(item); continue
            j = runs[0]; c = j['contract']; rows = j['rows']
            pc, _, pname = refs[(t, method)]
            _, inputs_w, _ = refs[(w, 'native')]
            if not (j['complete'] and j['preflight'] and len(rows) == 8):
                item['problems'].append('incomplete bounded run')
            if c['timing_pass'] != 0 or not all(r['seconds'] > 0 for r in rows):
                item['problems'].append('timing pass / timings')
            expected_case = dict(pc['case'], **({'eval': EVAL_FILE[w], 'l5_workload': w} if w != t else {}))
            if c['case'] != expected_case:
                item['problems'].append('case differs from the paper case (+ allowed off-task substitution)')
            if c['eval_sha'] != EVAL_SHA[w] or c['case']['eval'] != EVAL_FILE[w]:
                item['problems'].append('prompt file differs from the workload\'s Table-2 file')
            item['inputs_equal_to_workload_paper_inputs'] = sum(inputs_w.get(r['id']) == r['input_ids'] for r in rows)
            if item['inputs_equal_to_workload_paper_inputs'] != len(rows):
                item['problems'].append('prompt tokens differ from the workload\'s paper Table-2 inputs')
            for k in SAME:
                if c.get(k) != pc.get(k):
                    item['problems'].append(f'{k} differs from the paper ({pname[:12]})')
            for k in CRITICAL:
                if c['code'].get(k) != pc['code'].get(k):
                    item['problems'].append(f'evaluator code {k} differs')
            if c['code'].get('l45/l45_eval.py') != sha(PKG / 'l45_eval.py') or any(k.startswith('l1/') for k in c['code']):
                item['problems'].append('wrapper code map entries')
            if method == 'mapped' and c['checkpoint_sha'] != l1_templates[f'{t}/test/mapped']['checkpoint_sha']:
                item['problems'].append('mapped preflight checkpoint is not L1\'s audited fit-preflight export')
            if (method == 'mapped') != bool(c['checkpoint_sha']):
                item['problems'].append('checkpoint presence')
            if c != predicted(t, w, method):
                diff = sorted(k for k in set(c) | set(predicted(t, w, method)) if c.get(k) != predicted(t, w, method).get(k))
                item['problems'].append(f'contract differs from the L1-template prediction in {diff}')
            long_row = rows[-1]
            item['longest_prompt'] = dict(id=long_row['id'], cap=long_row['cap'], output_tokens=len(long_row['output_ids']),
                                          finish=long_row['finish_reason'], tps=len(long_row['output_ids']) / long_row['seconds'])
            if method == 'mapped':
                ref = {r['id']: r['output_ids'] for r in found.get((t, w, 'native'), [{'rows': []}])[0]['rows']}
                item['info_output_prefix_equal_vs_native'] = sum(ref[r['id']][:len(r['output_ids'])] == r['output_ids'][:len(ref[r['id']])]
                                                                 for r in rows if r['id'] in ref)
            item['passed'] = not item['problems']; ok &= item['passed']
            templates[f'{t}->{w}/{method}'] = c
            report.append(item)
    limits = {}
    for t, w in L5_CELLS:
        hit = any(i.get('longest_prompt', {}).get('finish') == 'length' and i['longest_prompt']['cap'] == 2048
                  for i in report if i['cell'].startswith(f'{t}->{w}/'))
        limits[f'{t}->{w}'] = LONG_LIMIT if (w == 'kicad' or hit) else 20
    write(PKG / 'audit/eval_preflight_audit.json', dict(passed=ok, cases=report, l5_limits=limits, timestamp=now()))
    for i in report:
        lp = i.get('longest_prompt', {})
        print(f"{i['cell']:<28} {'PASS' if i.get('passed') else 'FAIL'} inputs={i.get('inputs_equal_to_workload_paper_inputs')} "
              f"long={lp.get('output_tokens')}/{lp.get('finish')} {i['problems']}")
    if not ok:
        print('NOT RELEASED'); return
    write(PKG / 'validation/eval_templates.json', templates)
    print('EVAL_PREFLIGHTS_PASSED; templates staged; L5 time limits', limits)


def l4(src, o1):
    templates = read(PKG / 'validation/eval_templates.json'); lr = binding()['lr']
    kinds = PRIMARY + (O1 if o1 else [])
    jobs, skipped = {}, []
    for d in DOMAINS:
        c = copy.deepcopy(templates[f'{d}->{d}/native']); c['timing_pass'] = 0; k = digest(c)
        release(k, f'L4 native drift check {d} pass 0: audited bounded preflight contract with timing_pass=0.')
        jobs[f'l4_{d}_native_p0'] = dict(domain=d, method='native', timing_pass=0, key=k)
        for kind in kinds:
            tag = lr[kind][d]
            if not tag:
                skipped.append(f'{kind}/{d}: no L1-selected LR'); continue
            for n in SIZES:
                rid = f'4b_{d}_subset43_{kind}_lr{tag}_n{n}'
                idx = src / 'fits_index' / f'{rid}.json'
                if not idx.exists():
                    skipped.append(f'{rid}: no export index (fit missing or diverged)'); continue
                e = read(idx)
                if not e['passed']:
                    skipped.append(f'{rid}: export audit failed'); continue
                assert (e['kind'], e['lr'], e['n'], e['domain']) == (kind, tag, n, d)
                c = copy.deepcopy(templates[f'{d}->{d}/mapped']); c['checkpoint_sha'] = e['export_sha256']; c['timing_pass'] = 0
                k = digest(c)
                release(k, f'L4 {rid} pass 0: audited on-task preflight contract with the independently audited export '
                           f'({e["export_sha256"][:12]}) and timing_pass=0.')
                jobs[f'l4_{d}_{kind}_n{n}_p0'] = dict(domain=d, kind=kind, n=n, lr=tag, run=rid, method='mapped', timing_pass=0, key=k,
                                                      checkpoint=f'rebuttal/runs/l45_maps_vs_lora_20261107/fits/{rid}/export/model.safetensors',
                                                      export_sha256=e['export_sha256'])
    write(PKG / 'validation/l4_eval_plan.json', dict(jobs=jobs, skipped=skipped, o1=o1, timestamp=now()))
    print('L4 releases staged:', len(jobs), 'jobs; skipped', skipped or 'none')


def l5():
    templates = read(PKG / 'validation/eval_templates.json'); b = binding()
    limits = read(PKG / 'audit/eval_preflight_audit.json')['l5_limits']
    if 'l5' not in b:
        raise SystemExit('bind the L1 checkpoints first (bind_l1.py --stage checkpoints)')
    jobs, skipped = {}, []
    for t, w in L5_CELLS:
        for p in NATIVE_PASSES:
            c = copy.deepcopy(templates[f'{t}->{w}/native']); c['timing_pass'] = p; k = digest(c)
            release(k, f'L5 unadapted {t}->{w} pass {p}: audited off-task preflight contract with timing_pass={p}.')
            jobs[f'l5_{t}_{w}_native_p{p}'] = dict(target=t, workload=w, method='native', timing_pass=p, key=k)
        for kind in L5_KINDS:
            for s, e in sorted(b['l5'].get(t, {}).get(kind, {}).items()):
                if not e.get('export_sha256'):
                    skipped.append(f'{t}->{w} {kind} subset {s}: L1 checkpoint not available'); continue
                c = copy.deepcopy(templates[f'{t}->{w}/mapped']); c['checkpoint_sha'] = e['export_sha256']; c['timing_pass'] = 0
                k = digest(c)
                release(k, f'L5 {t}->{w} {e["run"]} pass 0: audited off-task preflight contract with the L1 export audited by '
                           f'L1 ({e["export_sha256"][:12]}, L1 test_plan.json) and timing_pass=0.')
                jobs[f'l5_{t}_{w}_{kind}_s{s}_p0'] = dict(target=t, workload=w, kind=kind, subset=int(s), lr=e['lr'], run=e['run'],
                                                         method='mapped', timing_pass=0, key=k, checkpoint=e['checkpoint'],
                                                         export_sha256=e['export_sha256'])
    write(PKG / 'validation/l5_eval_plan.json', dict(jobs=jobs, skipped=skipped, limits=limits, timestamp=now()))
    print('L5 releases staged:', len(jobs), 'jobs; skipped', skipped or 'none')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'l4', 'l5'], required=True)
    ap.add_argument('src', nargs='?'); ap.add_argument('--o1', action='store_true')
    a = ap.parse_args()
    if a.stage == 'preflight':
        preflight(Path(a.src))
    elif a.stage == 'l4':
        l4(Path(a.src), a.o1)
    else:
        l5()


if __name__ == '__main__':
    main()
