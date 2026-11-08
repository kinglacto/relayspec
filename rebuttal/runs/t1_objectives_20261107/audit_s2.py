#!/usr/bin/env python3
"""Machine audit of the S2 captures (CPU, 2 cores). Gate G1a (preflight) / G1b (full). Writes
<pkg>/audit/s2_<stage>_audit.json (+ copy in the log directory); prints S2_<STAGE>_AUDIT_PASSED or exits 1.

Dense (phase2 capture.py) - summary complete, examples, contract_sha256 == revision(T1.json) == d24623bd... (the paper's
T1 cache contract), code_sha256 == the paper's 16,384-capture code map except the two later-added T2 files; for EVERY
record: id/order, token_hash == cohort, phase2 digest(full_ids) == token_hash, length/prompt length == cohort, positions ==
data.positions(ids, prompt_length) recomputed, field set, shapes (L x 20480, |pos| x 12800), BF16, backend; on a sample:
finite, native_context == target_context (T1 native layers = target layers), paired_target == target_context[positions].
Half (mse50 capture_phase2.py) - worker summaries complete and disjoint; for EVERY record: positions == mse50
select_positions recomputed, fraction .5, segment, seed, lengths, contract, previous_source_relative_error (paper: 0.0 for
all 16,384); per-id position counts / lengths == the paper's T1 half-capture record (reference/paper_half_T1_worker.json);
on a sample: finite, paired_target == dense target_context[positions] exactly, 25% view (mse25 select_positions) nested.
Preflight additionally decodes the 8 trajectories (first/last 160 characters of the response) for the manual review.
The full audit's data key (digest of the dense/half summaries, record counts and per-record file sizes) is what
release.py --stage s2_full pins and every fit contract binds.
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402

LATER_ADDED = {'experiments/dflash_phase2_20260913/finalize_t2.py', 'experiments/dflash_phase2_20260913/generate_t2.py'}
DENSE_FIELDS = {'id', 'full_ids', 'prompt_length', 'positions', 'target_context', 'native_context', 'paired_target',
                'paired_source', 'token_hash', 'contract_sha256', 'backend', 'hidden_state_offset'}
HALF_FIELDS = {'id', 'token_hash', 'contract_sha256', 'positions', 'paired_source', 'paired_target', 'segment', 'fraction',
               'seed', 'prompt_length', 'sequence_length', 'previous_source_relative_error'}


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def audit(stage, sample_every):
    import torch
    sys.path.insert(0, str(T.OLD))
    data = module(T.OLD / 'data.py', 't1o_audit_phase2_data')         # data.positions (dense 32 positions)
    half_sampling = module(T.MSE50 / 'sampling.py', 't1o_audit_mse50_sampling')
    quarter_sampling = module(T.MSE25 / 'sampling.py', 't1o_audit_mse25_sampling')
    ref = T.read(PKG / 'reference/paper_reference.json')
    paper_half = T.read(PKG / 'reference/paper_half_T1_worker.json')['records']
    preflight = stage == 'preflight'
    n = 8 if preflight else T.N_ALL
    rows = T.read(T.COHORT)['rows'][:n]
    dense_root = T.DENSE_PF if preflight else T.DENSE
    half_root = T.HALF_PF if preflight else T.HALF
    problems, out = [], dict(stage=stage, records=n)

    def need(cond, message):
        if not cond:
            problems.append(message)
        return cond

    summary = T.read(dense_root / 'summary.json')
    code = summary.get('code_sha256', {})
    paper_code = ref['dense_capture']['code_sha256']
    code_diff = sorted(k for k in set(code) | set(paper_code) if code.get(k) != paper_code.get(k))
    out['dense_summary'] = {k: v for k, v in summary.items() if k != 'code_sha256'}
    out['dense_code_diff_vs_paper'] = code_diff
    need(summary.get('complete') and summary.get('examples') == n, 'dense summary incomplete')
    need(summary.get('contract_sha256') == T.CONFIG_REVISION, 'dense contract differs from the paper T1 cache contract')
    need(set(code_diff) <= LATER_ADDED, f'dense code map differs from the paper beyond {sorted(LATER_ADDED)}: {code_diff}')
    workers = sorted(half_root.glob('worker_*.json'))
    worker_values = [T.read(w) for w in workers]
    out['half_workers'] = [{k: v for k, v in w.items() if k != 'comparisons'} for w in worker_values]
    need(worker_values and all(w.get('complete') and w.get('contract_sha256') == T.CONFIG_REVISION for w in worker_values),
         'half worker summaries incomplete')
    if not preflight:
        need(sum(w['examples'] for w in worker_values) == n and len(worker_values) == T.HALF_WORKERS, 'half worker counts')
    errors, sizes, samples, decoded = [], [], [], []
    tok = None
    if preflight:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(T.ROOT / T.read(T.CONFIG)['target_model']), local_files_only=True)
    for i, row in enumerate(rows):
        stem = T.p2digest(row['id'])
        dpath, hpath = dense_root / f'{stem}.pt', half_root / f'{stem}.pt'
        if not need(dpath.is_file() and hpath.is_file(), f'missing record {i} {row["id"]}'):
            continue
        d = torch.load(dpath, weights_only=True, mmap=True, map_location='cpu')
        h = torch.load(hpath, weights_only=True, mmap=True, map_location='cpu')
        ids = d['full_ids']
        ok = (set(d) == DENSE_FIELDS and d['id'] == row['id'] and d['token_hash'] == row['token_hash'] == T.p2digest(ids)
              and len(ids) == row['length'] and d['prompt_length'] == row['length'] - row['response_length']
              and d['positions'] == data.positions(ids, d['prompt_length']) and d['contract_sha256'] == T.CONFIG_REVISION
              and d['backend'] == 'transformers_sdpa' and d['hidden_state_offset'] == 1
              and tuple(d['target_context'].shape) == (len(ids), 20480) and d['target_context'].dtype == torch.bfloat16
              and tuple(d['paired_source'].shape) == (len(d['positions']), 12800))
        need(ok, f'dense record {i} {row["id"]} fails the format/identity checks')
        hpos = half_sampling.select_positions(row['token_hash'], d['prompt_length'], len(ids), 'prompt_response')
        okh = (set(h) == HALF_FIELDS and h['id'] == row['id'] and h['token_hash'] == row['token_hash']
               and h['contract_sha256'] == T.CONFIG_REVISION and h['positions'] == hpos and h['fraction'] == .5
               and h['segment'] == 'prompt_response' and h['seed'] == 42 and h['prompt_length'] == d['prompt_length']
               and h['sequence_length'] == len(ids) and tuple(h['paired_source'].shape) == (len(hpos), 12800)
               and tuple(h['paired_target'].shape) == (len(hpos), 20480))
        need(okh, f'half record {i} {row["id"]} fails the format/identity checks')
        p = paper_half.get(row['id'])
        need(p is not None and p == [len(hpos), len(ids), d['prompt_length']],
             f'half record {i} differs from the paper half capture record {p}')
        errors.append(float(h['previous_source_relative_error']))
        sizes.append([row['id'], dpath.stat().st_size, hpath.stat().st_size])
        if preflight or i % sample_every == 0:
            t = d['target_context']
            q = quarter_sampling.select_positions(row['token_hash'], d['prompt_length'], len(ids), 'prompt_response')
            check = dict(index=i, id=row['id'], length=len(ids), positions=len(d['positions']), half_positions=len(hpos),
                         finite=bool(torch.isfinite(t).all() and torch.isfinite(d['paired_source']).all()
                                     and torch.isfinite(h['paired_source']).all()),
                         native_is_target=bool(torch.equal(d['native_context'], t)),
                         dense_paired_target_exact=bool(torch.equal(d['paired_target'], t[d['positions']])),
                         half_paired_target_exact=bool(torch.equal(h['paired_target'], t[hpos])),
                         quarter_nested=set(q) <= set(hpos), quarter_positions=len(q),
                         target_absmax=float(t.float().abs().max()), source_absmax=float(h['paired_source'].float().abs().max()))
            samples.append(check)
            need(all(check[k] for k in ('finite', 'native_is_target', 'dense_paired_target_exact', 'half_paired_target_exact',
                                        'quarter_nested')), f'sample check failed for record {i}: {check}')
            if tok is not None:
                text = tok.decode(ids[d['prompt_length']:], skip_special_tokens=False)
                decoded.append(dict(id=row['id'], prompt=tok.decode(ids[:d['prompt_length']])[-200:], response_head=text[:160],
                                    response_tail=text[-160:], response_tokens=len(ids) - d['prompt_length']))
    out['previous_source_relative_error'] = dict(max=max(errors) if errors else None, nonzero=sum(e != 0 for e in errors),
                                                 paper='0.0 for all 16,384 (results/node08/dflash_mse50_20260914/.../T1/worker_0.json)')
    out['samples'] = samples
    out['decoded'] = decoded
    out['bytes'] = dict(dense=sum(s[1] for s in sizes), half=sum(s[2] for s in sizes))
    out['data_key'] = T.digest(dict(config_revision=T.CONFIG_REVISION, cohort_sha256=T.COHORT_SHA256, records=n,
                                    dense_summary={k: v for k, v in summary.items() if k not in ('prefill_and_persistence_seconds',
                                                                                                  'wall_seconds')},
                                    half_contracts=sorted({w['contract_sha256'] for w in worker_values}),
                                    files=sizes))
    out['problems'] = problems[:200]
    out['problem_count'] = len(problems)
    out['passed'] = not problems
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['preflight', 'full'], required=True)
    ap.add_argument('--sample-every', type=int, default=256)
    a = ap.parse_args()
    T.guard('s2_preflight_authorized' if a.stage == 'preflight' else 's2_capture_authorized')
    result = audit(a.stage, a.sample_every)
    result['job'] = os.environ.get('SLURM_JOB_ID')
    path = PKG / 'audit' / f's2_{a.stage}_audit.json'
    T.write(path, result)
    T.write(Path(T.LOGS) / path.name, result)
    print(f'S2_{a.stage.upper()}_AUDIT_PASSED' if result['passed'] else f"S2_{a.stage.upper()}_AUDIT_FAILED {result['problems'][:5]}",
          result['data_key'], flush=True)
    sys.exit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
