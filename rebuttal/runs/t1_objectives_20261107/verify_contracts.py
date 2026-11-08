#!/usr/bin/env python3
"""Contract diff against the paper's own records (CPU, local). Prints CONTRACTS IDENTICAL... or exits 1.

  verify_contracts.py --stage s2   <copy>   # S2 dense/half summaries vs the paper's T1 capture records
  verify_contracts.py --stage fit  <copy>   # every fit summary's cell/recipe/code map vs the paper fit records
  verify_contracts.py --stage eval <copy>   # every evaluation (preflight or full) contract vs the paper's T1 contract

<copy> = rsync copy of the node package directory (summaries/contracts only).
Allowed differences, and nothing else:
  s2   dense: examples (16,384 = the paper), timing fields; code map: the two T2 files added to the phase2 tree after the
       paper's capture. half: per-worker counts (2 workers vs the paper's 1), timing.
  fit  paper-cell arms: none in the cell; new arms: id, recipe.lr, the 'rebuttal' block (arm, Eq. 5 mode, lambda).
       Code map: the same two later-added files. Timing/peak-memory/loss values are results, not contract.
  eval checkpoint_sha (new checkpoints), timing_pass, the code map beyond evaluate.py/common.py (wrapper entries and
       paper_expansion files added after the paper's T1 runs); dev-cohort keys additionally case.eval, case.cohort, eval_sha.
       Reference contracts: experiments/paper_expansion_20260919/evaluations (mapped T1 subset43 pass 0; native pass 1),
       copied in reference/paper_t1_eval_contracts.json.
"""
import argparse
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402

LATER = {'experiments/dflash_phase2_20260913/finalize_t2.py', 'experiments/dflash_phase2_20260913/generate_t2.py'}
EVAL_ALLOWED = {'checkpoint_sha', 'timing_pass', 'code'}
DEV_ALLOWED = EVAL_ALLOWED | {'case.eval', 'case.cohort', 'eval_sha'}


def stage_s2(src):
    ref = T.read(PKG / 'reference/paper_reference.json')
    problems = []
    dense = T.read(src / 's2/dense/T1/summary.json')
    pd = ref['dense_capture']
    diff = [k for k in T.field_diff({k: v for k, v in dense.items() if k != 'code_sha256'},
                                    {k: v for k, v in pd.items() if k not in ('code_sha256', 'source')})
            if k not in ('prefill_and_persistence_seconds', 'wall_seconds')]
    code = sorted(k for k in set(dense['code_sha256']) | set(pd['code_sha256']) if dense['code_sha256'].get(k) != pd['code_sha256'].get(k))
    print('dense summary differences:', diff or 'none', '| code map differences:', code)
    if diff or not set(code) <= LATER:
        problems.append('dense')
    workers = [T.read(p) for p in sorted((src / 's2/half/cache/prompt_response/T1').glob('worker_*.json'))]
    ph = ref['half_capture']
    total = sum(w['examples'] for w in workers)
    same = all(w['complete'] and w['contract_sha256'] == ph['contract_sha256'] and w['generated_tokens'] == 0 for w in workers)
    errors = max((c['previous_source_relative_error'] for w in workers for c in w['comparisons']), default=None)
    print(f'half: {len(workers)} workers, {total} examples (paper {ph["examples"]}), contract identical {same}, '
          f'max previous-source relative error {errors} (paper {ph["previous_source_relative_error_max"]})')
    if total != ph['examples'] or not same:
        problems.append('half')
    return problems


def stage_fit(src):
    sys.path.insert(0, str(PKG))
    from audit_fit import expected_cell
    ref = T.read(PKG / 'reference/paper_reference.json')
    paper_code = ref['fits']['T1_mse25_n16384_e3_lr0.001']['code_sha256']
    problems = []
    for arm, a in T.ARMS.items():
        if a['pair'] != 'T1':
            continue
        path = src / Path(T.run_dir(arm)).relative_to(PKG) / 'summary.json'
        if not path.is_file():
            print(f'{arm:<20} not present')
            continue
        s = T.read(path)
        expect = expected_cell(arm, False)
        base = ref['fits'].get(a['cell']) if a.get('paper_cell') else None
        cell_diff = T.field_diff(s['cell'], base['cell'] if base else expect)
        code = sorted(k for k in set(s['code_sha256']) | set(paper_code) if s['code_sha256'].get(k) != paper_code.get(k))
        vs_base = None
        if not a.get('paper_cell'):
            if a['trainer'] == 'mse25':
                paper_base = next(c for c in T.read(T.MSE25 / 'manifest.json')['fits'] if c['id'] == a['base_cell'])
                vs_base = T.field_diff(dict(s['cell'], loss=None), dict(paper_base, loss=None))
            else:
                paper_base = ref['fits'].get(f"T1_sweep_{a['loss']}_n8192_a32_e3")
                vs_base = T.field_diff(s['cell'], paper_base['cell']) if paper_base else None
        print(f"{arm:<20} cell diff vs {'paper' if base else 'expected'}: {cell_diff or 'none'} | vs paper base: {vs_base} | "
              f"code diff: {code or 'none'} | contract {s['contract_sha256'][:12]}")
        if cell_diff or not set(code) <= LATER or s['contract_sha256'] != T.CONFIG_REVISION:
            problems.append(arm)
    return problems


def stage_eval(src):
    ref = T.read(PKG / 'reference/paper_t1_eval_contracts.json')
    problems = []
    files = sorted((src / 'preflight_eval').glob('*/part0.json')) + sorted((src / 'evaluations').glob('*/part*.json'))
    for f in files:
        v = T.read(f)
        c = v['contract']
        if c['case'].get('pair') != 'T1':
            continue
        dev = c['case'].get('cohort') == T.DEV_MARKER
        task = next(t for t in T.TASKS if c['case']['eval'] in (T.CONF_FILES[t], T.DEV_FILES[t]))
        paper = ref[task]['native' if c['method'] == 'native' else 'mapped']['contract']
        diff = T.field_diff(c, paper)
        allowed = DEV_ALLOWED if dev else EVAL_ALLOWED
        bad = [k for k in diff if k not in allowed]
        code_ok = c['code'].get('evaluate.py') == paper['code'].get('evaluate.py') and c['code'].get('common.py') == paper['code'].get('common.py')
        if bad or not code_ok:
            problems.append(str(f))
        print(f"{f.parent.name[:12]} {c['method']:<6} {task:<5} pass {c['timing_pass']} {'dev ' if dev else ''}"
              f"diff={sorted(diff)} {'OK' if not bad and code_ok else 'DIFFERENT: ' + str(bad)}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['s2', 'fit', 'eval'], required=True)
    ap.add_argument('src', type=Path)
    a = ap.parse_args()
    problems = dict(s2=stage_s2, fit=stage_fit, eval=stage_eval)[a.stage](a.src)
    if problems:
        print('CONTRACTS DIFFER', problems[:10])
        sys.exit(1)
    print(f'CONTRACTS IDENTICAL to the paper records except the allowed fields ({a.stage})')


if __name__ == '__main__':
    main()
