#!/usr/bin/env python3
"""Local CPU preparation (no GPU, no Turing writes). Builds the package's frozen inputs from the repository's own records:

  data/t1_tokens.sha256            sha256 of all 16,384 saved T1 token files (= mixed_fit_t1_20260925/data/sources/
                                   T1_tokens.sha256, re-verified read-only on Turing 2026-11-07 by sha256sum over ssh)
  reference/paper_reference.json   paper values used by the audits and reproduction checks (fit records, eval records,
                                   Table 22 / Table 3-4 cells, the paper's T1 capture records), each with its source file
  reference/paper_half_T1_worker.json  per-id [50% positions, length, prompt length] of the paper's T1 half capture
  reference/paper_t1_eval_contracts.json  the paper's canonical-evaluator T1 contracts (mapped pass 0 and native pass 1,
                                   per task) for verify_contracts.py
  required_files.sha256            every pinned reused file + this package's code/reference files (sha256sum -c format,
                                   paths relative to the node root); every job checks it under the extraction lock
  execution_policy.json            all flags false (only if absent)

  prepare_package.py            # write
  prepare_package.py --check    # recompute and compare; exit 1 on any difference
"""
import argparse
import glob
import json
import statistics
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402

ROOT = T.ROOT
MIXED_TOKENS = ROOT / 'experiments/mixed_fit_t1_20260925/data/sources/T1_tokens.sha256'
MIXED_COHORT = ROOT / 'experiments/mixed_fit_t1_20260925/data/sources/T1_cohort.json'
REMOTE_TOKENS = Path('/tmp/claude-1000/-home-yashas-spec-decode/21fb1e72-e09d-480d-94b9-cfda34abfae5/scratchpad/t1_tokens_remote_20261107.sha256')
P2M = ROOT / 'experiments/dflash_phase2_20260913/measurements'
SOURCES = {
    'dense_summary': 'experiments/dflash_phase2_20260913/results/node08/cache/T1/summary.json',
    'half_worker': 'experiments/dflash_mse50_20260914/results/node08/dflash_mse50_20260914/cache/prompt_response/T1/worker_0.json',
    'canonical_fit': 'experiments/dflash_phase2_final_20260915/artifacts/T1/selected_fit/summary.json',
    'identity_retry': 'experiments/dflash_identity_20260915/comparison.json',
    'table22': 'ICLR_v2/sections/objectives_table.tex',
    'table34_same': 'ICLR_v2/generated/samedomain_rows.tex',
    'table34_cross': 'ICLR_v2/generated/crossdomain_rows.tex',
}
PAPER_FIT_RUNS = {   # cell -> summary file (local paper records)
    'T1_mse25_n16384_e3_lr0.001': SOURCES['canonical_fit'],
    'T1_sweep_auf_n8192_a32_e3': 'experiments/dflash_phase2_20260913/runs/T1_sweep_auf_n8192_a32_e3/summary.json',
    'T1_sweep_decay7_n8192_a32_e3': 'experiments/dflash_phase2_20260913/runs/T1_sweep_decay7_n8192_a32_e3/summary.json',
    'T1_sweep_mse_n8192_a32_e3': 'experiments/dflash_phase2_20260913/runs/T1_sweep_mse_n8192_a32_e3/summary.json',
    'T1_mse50_n8192_e3_lr0.001': 'experiments/dflash_phase2_20260913/runs/T1_mse50_n8192_e3_lr0.001/summary.json',
}
PAPER_EVALS = {      # cell -> per-task record pattern ({t} = task); phase2 evaluator records (same prompts, same upstream generation)
    'native': 'experiments/dflash_phase2_20260913/measurements/T1_native_{t}_part0.json',
    'T1_mse25_n16384_e3_lr0.001': 'experiments/dflash_phase2_final_20260915/artifacts/T1/selected_standalone/T1_mse25_n16384_e3_lr0.001_{t}_part0.json',
    'T1_mse25_n8192_e3_lr0.001': 'paper/phase2/data/T1_mse25_n8192_e3_lr0.001_{t}_part0.json',
    'T1_sweep_auf_n8192_a32_e3': 'experiments/dflash_phase2_20260913/measurements/T1_sweep_auf_n8192_a32_e3_{t}_part0.json',
    'T1_sweep_decay7_n8192_a32_e3': 'experiments/dflash_phase2_20260913/measurements/T1_sweep_decay7_n8192_a32_e3_{t}_part0.json',
    'T1_sweep_mse_n8192_a32_e3': 'experiments/dflash_phase2_20260913/measurements/T1_sweep_mse_n8192_a32_e3_{t}_part0.json',
    'T1_mse50_n8192_e3_lr0.001': 'experiments/dflash_phase2_20260913/measurements/T1_mse50_n8192_e3_lr0.001_{t}_part0.json',
}
# Paper table cells (quoted from the generated LaTeX; checked against the records below where both exist)
TABLE22_CROSS = {   # objectives_table.tex, cross-transfer block: x native (math, gsm, code, chat), 8,192 trajectories
    'Reconstruction, MSE100': [0.998, 0.990, 0.828, 0.891], 'Reconstruction, MSE50': [0.999, 0.975, 0.832, 0.888],
    'Decaying cross-entropy': [0.886, 0.919, 0.406, 0.573], 'Accept-until-fail': [0.884, 0.911, 0.385, 0.558]}
TABLE34_T1 = {      # Qwen3-8B <- Qwen3-4B NuminaMath fits, temperature 0, 3-fit means: (x native, tau)
    'math': [0.999, 7.99], 'gsm': [0.985, 6.23], 'code': [0.839, 4.76], 'chat': [0.897, 2.89]}


def tau_tps(path, key):
    d = T.read(ROOT / path)
    rows = d['rows']
    steps = [x for r in rows for x in r[key]]
    return dict(prompts=len(rows), complete=d.get('complete'), tau=sum(steps) / len(steps),
                tps=statistics.mean(len(r['output_ids']) / float(r['seconds']) for r in rows),
                output_tokens=sum(len(r['output_ids']) for r in rows), source=path, source_sha256=T.sha(ROOT / path))


def paper_reference():
    ref = dict(note='All values computed from local paper records; tau = pooled emitted tokens per verification step '
                    '(incl. bonus); tps = mean over prompts of output tokens / request seconds.')
    dense = T.read(ROOT / SOURCES['dense_summary'])
    ref['dense_capture'] = dict(dense, source=SOURCES['dense_summary'])
    half = T.read(ROOT / SOURCES['half_worker'])
    ref['half_capture'] = dict({k: v for k, v in half.items() if k != 'comparisons'}, source=SOURCES['half_worker'],
                               previous_source_relative_error_max=max(c['previous_source_relative_error'] for c in half['comparisons']))
    fits = {}
    for cell, path in PAPER_FIT_RUNS.items():
        s = T.read(ROOT / path)
        fits[cell] = dict(cell=s['cell'], examples=s['examples'], updates=s['updates'], training_seconds=s['training_seconds'],
                          first_loss=s['history'][0]['loss'], last_loss=s['history'][-1]['loss'], contract_sha256=s['contract_sha256'],
                          code_sha256=s['code_sha256'], rerun_source_sha256=s.get('rerun_source_sha256'),
                          sampling_manifest_sha=T.digest(s['sampling_manifest']) if 'sampling_manifest' in s else None,
                          source=path)
    ref['fits'] = fits
    evals = {}
    for cell, pattern in PAPER_EVALS.items():
        key = 'emitted_lengths'
        evals[cell] = {t: tau_tps(pattern.format(t=t), key) for t in T.TASKS}
    for cell in evals:
        if cell != 'native':
            for t in T.TASKS:
                evals[cell][t]['x_native'] = evals[cell][t]['tps'] / evals['native'][t]['tps']
    ref['evals_phase2_harness'] = evals
    canonical = {}
    for f in sorted(glob.glob(str(ROOT / 'experiments/paper_expansion_20260919/evaluations/*/part0.json'))):
        d = T.read(f)
        c = d['contract']
        if c['case'].get('pair') != 'T1' or c['temperature'] != 0 or not d.get('complete') or c.get('timing_smoke'):
            continue
        task = next(t for t in T.TASKS if c['case']['eval'] == T.CONF_FILES[t])
        rel = str(Path(f).relative_to(ROOT))
        name = c['method'] if c['method'] == 'native' else f"mapped_{c['checkpoint_sha'][:8]}"
        canonical.setdefault(name, {}).setdefault(task, []).append(dict(timing_pass=c['timing_pass'], **tau_tps(rel, 'acceptance_lengths')))
    ref['evals_canonical_harness'] = canonical
    ref['table22_cross_x_native'] = dict(values=TABLE22_CROSS, order=list(T.TASKS), source=SOURCES['table22'])
    ref['table34_t1_numina'] = dict(values=TABLE34_T1, source=[SOURCES['table34_same'], SOURCES['table34_cross']])
    ident = T.read(ROOT / SOURCES['identity_retry'])
    ref['identity_retry_equal_lr'] = dict(rows=ident['rows'], fits=ident['fits'], source=SOURCES['identity_retry'],
                                          note='rectangular-identity init, LR 1e-3 for all losses, 8,192 examples; '
                                               'differs from E10b in initialization (E10b keeps Xavier seed 42)')
    # consistency: the records reproduce the paper's Table 22 rows for the AUF/decay/MSE50 cells
    check = {}
    for label, cell in [('Accept-until-fail', 'T1_sweep_auf_n8192_a32_e3'), ('Decaying cross-entropy', 'T1_sweep_decay7_n8192_a32_e3'),
                        ('Reconstruction, MSE50', 'T1_mse50_n8192_e3_lr0.001')]:
        check[label] = [round(evals[cell][t]['x_native'], 3) for t in T.TASKS] == TABLE22_CROSS[label]
    ref['table22_records_reproduce'] = check
    return ref


def half_worker():
    half = T.read(ROOT / SOURCES['half_worker'])
    return dict(source=SOURCES['half_worker'], source_sha256=T.sha(ROOT / SOURCES['half_worker']),
                records={c['id']: [c['positions'], c['length'], c['prompt_length']] for c in half['comparisons']})


def eval_contracts():
    out = {}
    for f in sorted(glob.glob(str(ROOT / 'experiments/paper_expansion_20260919/evaluations/*/part0.json'))):
        d = T.read(f)
        c = d['contract']
        if c['case'].get('pair') != 'T1' or c['temperature'] != 0 or not d.get('complete'):
            continue
        task = next(t for t in T.TASKS if c['case']['eval'] == T.CONF_FILES[t])
        if c['method'] == 'mapped' and c['timing_pass'] == 0 and c['checkpoint_sha'].startswith('3565bc6a'):
            out.setdefault(task, {})['mapped'] = dict(contract=c, key=d['key'], source=str(Path(f).relative_to(ROOT)))
        if c['method'] == 'native' and c['timing_pass'] == 1:
            out.setdefault(task, {})['native'] = dict(contract=c, key=d['key'], source=str(Path(f).relative_to(ROOT)))
    assert all(set(out[t]) == {'mapped', 'native'} for t in T.TASKS), out.keys()
    return out


def tokens_list():
    mixed = sorted(MIXED_TOKENS.read_text().splitlines())
    if REMOTE_TOKENS.is_file():
        remote = sorted(REMOTE_TOKENS.read_text().splitlines())
        if remote != mixed:
            raise RuntimeError('remote token hashes differ from the mixed-fit pins')
    if T.sha(MIXED_COHORT) != T.COHORT_SHA256:
        raise RuntimeError('local cohort copy changed')
    cohort = T.read(MIXED_COHORT)['rows']
    files = {line.split(maxsplit=1)[1] for line in mixed}
    if len(mixed) != T.N_ALL or {r['tokens_file'] for r in cohort} != files:
        raise RuntimeError('token pins do not cover the cohort')
    return '\n'.join(mixed) + '\n'


def required_files(extra_text):
    lines = [f'{h}  {rel}' for rel, h in sorted(T.PINS.items())]
    names = sorted(p.name for p in PKG.glob('*.py'))
    for n in names:
        lines.append(f'{T.sha(PKG / n)}  {T.REL}/{n}')
    for rel, text in extra_text.items():
        import hashlib
        lines.append(f'{hashlib.sha256(text.encode()).hexdigest()}  {T.REL}/{rel}')
    return '\n'.join(lines) + '\n'


def outputs():
    out = {
        'data/t1_tokens.sha256': tokens_list(),
        'reference/paper_reference.json': json.dumps(paper_reference(), indent=2) + '\n',
        'reference/paper_half_T1_worker.json': json.dumps(half_worker()) + '\n',
        'reference/paper_t1_eval_contracts.json': json.dumps(eval_contracts(), indent=2) + '\n',
    }
    out['required_files.sha256'] = required_files(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    T.verify_pins()
    files = outputs()
    bad = []
    for rel, text in files.items():
        path = PKG / rel
        if a.check:
            if not path.is_file() or path.read_text() != text:
                bad.append(rel)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    policy = PKG / 'execution_policy.json'
    if not policy.is_file() and not a.check:
        T.write(policy, dict(**{k: False for k in T.STAGES + T.OPTIONAL},
                             note='Prepared 2026-11-07; nothing is authorized. The operator sets one flag at a time after the '
                                  'user go-ahead and the previous gate (README runbook), then rebuilds and uploads the bundle.'))
    if a.check and any(v for v in T.read(policy).values() if isinstance(v, bool)):
        print('note: some policy flags are true')
    ref = json.loads(files['reference/paper_reference.json'])
    print('table22 records reproduce:', ref['table22_records_reproduce'])
    if bad:
        print('CHECK FAILED', bad)
        sys.exit(1)
    print('PREPARE_OK' if not a.check else 'CHECK_OK', len(files), 'files')


if __name__ == '__main__':
    main()
