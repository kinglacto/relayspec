#!/usr/bin/env python3
"""Verify which Table-1 temperature-1 native passes can be reused as references (CPU only, local files).

A native reference is reused only if the saved Table 1 T=1 passes 0/1/2 have exactly the contract a new
native arm of this package would have, apart from the wrapper entries in `code`:
  same pair, same case (target, native drafter, layers, tokenizer, source model, warmup) and the SAME eval
  file with the same sha256 as cohort_selection.json; temperature 1, top-p 1, top-k 0, seed 0 reset per
  prompt, cap 2048, no smoke/trace/profile; evaluate.py and common.py (the executed evaluator code) equal to
  the current files; same upstream DFlash model.py, warmup and (T4) greedy bridge hashes; key == digest(contract);
  complete 128-row non-preflight results; identical non-pass contract fields and identical outputs across the
  three passes.
Candidates: LiveCodeBench cohort for T1/T2/T4 and the Qwen Chat cohort for T1/T2. The T4 Chat cohort of the
in-domain study is a re-rendering (different Llama template date), and the CodeAlpaca cohort has never been run
at T=1, so both get new native arms (make_jobs.py).  Writes reused_natives.json.
"""
import copy, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / 'experiments/paper_expansion_20260919'
COHORT = json.loads((HERE / 'cohort_selection.json').read_text())
CANDIDATES = [('T1', 'lcb'), ('T1', 'chat'), ('T2', 'lcb'), ('T2', 'chat'), ('T4', 'lcb')]
TASK = {'lcb': 'code', 'chat': 'chat'}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


def native_case(pair, task):
    c = json.loads((ROOT / f'experiments/dflash_phase2_20260913/configs/{pair}.json').read_text())
    return dict(target=c['target_model'], adapter=None, tokenizer=c['target_model'], draft=c['native_draft'],
                source_model=c['source_model'], layers=c['native_layers'], eval=c['eval'][task], warmup=c['warmup'], pair=pair)


def main():
    local = dict(evaluate=sha(EXP / 'evaluate.py'), common=sha(EXP / 'common.py'),
                 upstream=sha(ROOT / 'experiments/dflash_transformers_20260912/upstream/dflash/model.py'),
                 bridge=sha(ROOT / 'experiments/dflash_phase2_20260913/t4/generation.py'))
    runs = []
    for f in sorted((EXP / 'evaluations').glob('*/part0.json')):
        j = json.loads(f.read_text())
        c = j['contract']
        if c['method'] == 'native' and c['temperature'] == 1.0 and c['case'].get('pair'):
            runs.append((f, j))
    out, ok_all = {}, True
    for pair, cohort in CANDIDATES:
        case = native_case(pair, TASK[cohort])
        problems = []
        if case['eval'] != COHORT[pair][cohort]: problems.append('cohort_selection eval differs from the canonical file')
        eval_sha, warm_sha = sha(ROOT / case['eval']), sha(ROOT / case['warmup'])
        passes = {}
        for f, j in runs:
            if j['contract']['case'] == case:
                passes.setdefault(j['contract']['timing_pass'], []).append((f, j))
        if sorted(passes) != [0, 1, 2] or any(len(v) != 1 for v in passes.values()):
            problems.append(f'passes found: { {k: len(v) for k, v in passes.items()} }')
        rec = dict(pair=pair, cohort=cohort, eval=case['eval'], eval_sha256=eval_sha, passes={})
        base = None
        for r in sorted(passes):
            if len(passes[r]) != 1: continue
            f, j = passes[r][0]; c = j['contract']
            chk = {
                'complete_128_rows': j.get('complete') and not j.get('preflight') and len(j['rows']) == 128 and len({x['id'] for x in j['rows']}) == 128,
                'key': j['key'] == digest(c) == f.parent.name,
                'eval_sha': c['eval_sha'] == eval_sha, 'warmup_sha': c['warmup_sha'] == warm_sha,
                'sampling': (c['temperature'], c['top_p'], c['top_k'], c['seed'], c['cap']) == (1.0, 1, 0, 0, 2048)
                            and c['sampling_seed_policy'] == 'seed reset for each prompt, same across fits',
                'no_smoke_trace': not c['timing_smoke'] and not c['profile_bridge'] and not c['trace_prompts'] and not c['trace_only'],
                'evaluator_code': c['code'].get('evaluate.py') == local['evaluate'] and c['code'].get('common.py') == local['common'],
                'upstream': c['upstream_sha'] == local['upstream'],
                'bridge': c['bridge_generator_sha'] == (local['bridge'] if pair == 'T4' else None),
                'positive_timings': all(x['seconds'] > 0 for x in j['rows']),
                'inputs_equal_cohort': [x['input_ids'] for x in j['rows']] == [x['prompt_token_ids'] for x in json.loads((ROOT / case['eval']).read_text())],
            }
            stripped = copy.deepcopy(c); stripped.pop('timing_pass')
            if base is None: base = (stripped, j)
            else:
                chk['same_contract_as_pass0'] = stripped == base[0]
                chk['outputs_equal_pass0'] = [x['output_ids'] for x in j['rows']] == [x['output_ids'] for x in base[1]['rows']]
            problems += [f'pass {r}: {k}' for k, v in chk.items() if not v]
            rows = j['rows']
            acc = [a for x in rows for a in x['acceptance_lengths']]
            rec['passes'][r] = dict(key=j['key'], file=str(f.relative_to(ROOT)), job_id=j.get('job_id'), gpu=j.get('gpu_name'),
                                    mean_request_tps=sum(len(x['output_ids']) / x['seconds'] for x in rows) / len(rows),
                                    acceptance=sum(acc) / len(acc), request_seconds=sum(x['seconds'] for x in rows))
        if base:
            c = base[0]
            rec['versions'] = c['versions']
            rec['artifact_sha256'] = {k[k.index('model_staging/'):]: v for k, v in c['artifact_sha256'].items() if 'model_staging/' in k}
            rec['code_differences_vs_current_expansion_dir'] = sorted(
                k for k in set(c['code']) | {p.name for p in EXP.glob('*.py')}
                if c['code'].get(k) != (sha(EXP / k) if (EXP / k).is_file() else None))
        rec['reusable'] = not problems; rec['problems'] = problems; ok_all &= not problems
        out[f'{pair}/{cohort}'] = rec
        print(f'{pair}/{cohort}', 'REUSE' if not problems else 'NOT REUSABLE', problems,
              'non-executed code files differing:', rec.get('code_differences_vs_current_expansion_dir'))
    (HERE / 'reused_natives.json').write_text(json.dumps(dict(all_reusable=ok_all, local_hashes=local, references=out), indent=1) + '\n')
    print('ALL REUSABLE' if ok_all else 'SOME NOT REUSABLE: make_jobs.py adds native arms for them')


if __name__ == '__main__':
    main()
