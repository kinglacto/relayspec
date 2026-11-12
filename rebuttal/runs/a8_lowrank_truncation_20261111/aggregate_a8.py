#!/usr/bin/env python3
"""A8 aggregation (README section 3 definitions). Local, CPU.

  python3 aggregate_a8.py <node copy dir>   (copy holds evaluations/, gate/, exports/manifest.json)

Writes results/a8_results.json and results/A8_RESULTS.md. Missing/incomplete evaluations are listed, never filled.
"""
import sys
sys.dont_write_bytecode = True   # never leave .pyc files in experiments/
import hashlib
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_a8 as C  # noqa: E402

sys.path.insert(0, str(HERE.parents[2] / 'experiments/paper_expansion_20260919'))
from aggregate import metrics  # noqa: E402  (unchanged paper metrics)

NAMES = {'math': 'GSM8K', 'kicad': 'KiCad', 'nanocoder': 'NanoCoder'}
ARMN = {'maps': 'Maps (maps_full)', 'direct': 'Direct update (fusion_delta)'}


def out_sha(rows):
    return hashlib.sha256(json.dumps([[r['id'], r['output_ids']] for r in rows]).encode()).hexdigest()


def smallest(ks, frac, thr=0.98):
    plain = next((k for k in ks if frac.get(k) is not None and frac[k] >= thr), None)
    mono = None
    for i, k in enumerate(ks):
        if all(frac.get(j) is not None and frac[j] >= thr for j in ks[i:]):
            mono = k
            break
    return plain, mono


def main():
    copy = Path(sys.argv[1])
    campaign = sys.argv[2] if len(sys.argv) > 2 else 'a8'
    man = C.read(copy / 'exports/manifest.json')
    tpl = C.read(HERE / 'data/a3_dev_templates.json')['domains']
    gates = {}
    for g in sorted((copy / 'gate').glob('*.json')):
        r = C.read(g)
        if r['campaign'] == campaign and r['passed']:
            gates[(r['session'], r['cell'])] = r
    evals, missing = {}, []
    for arm in C.ARMS:
        for dom in C.DOMAINS:
            s = f'{arm}_{dom}'
            for cell in ['native_p0', 'native_p1', 'full'] + [f'k{k}' for k in C.RANKS]:
                g = gates.get((s, cell))
                p = copy / 'evaluations' / g['key'] / 'part0.json' if g else None
                if not (p and p.exists()):
                    missing.append(f'{s}/{cell}: no evaluation')
                    continue
                r = C.read(p)
                if not r.get('complete') or len(r['rows']) != 64:
                    missing.append(f'{s}/{cell}: incomplete ({len(r["rows"])}/64)')
                    continue
                m = metrics(r['rows'])
                evals[(s, cell)] = dict(key=g['key'], tps=m['mean_request_tps'], tau=m['average_acceptance'],
                                        cap_hits=m['cap_hits'], job=r.get('job_id'), gpu=r.get('gpu_name'),
                                        output_sha=out_sha(r['rows']), checkpoint_sha=r['contract']['checkpoint_sha'])
    res = dict(campaign=campaign, missing=missing, sessions={})
    for arm in C.ARMS:
        for dom in C.DOMAINS:
            s = f'{arm}_{dom}'
            run = C.RUNS[(arm, dom)]
            fit = man['fits'][run]
            n0, n1 = evals.get((s, 'native_p0')), evals.get((s, 'native_p1'))
            nat = [x['tps'] for x in (n0, n1) if x]
            den = statistics.mean(nat) if nat else None
            full = evals.get((s, 'full'))
            ref = tpl[dom]['reference'][arm]
            sess = dict(run=run, native_p0=n0, native_p1=n1, native_mean_tps=den,
                        native_drift=(n1['tps'] / n0['tps'] - 1) if n0 and n1 else None,
                        native_tau_equal=(n0['tau'] == n1['tau']) if n0 and n1 else None,
                        parity=dict(a3_tau=ref['tau'], a3_tps=ref['tps'], a3_output_sha=ref['output_sha'],
                                    full_tau=full and full['tau'], tau_equal=bool(full) and full['tau'] == ref['tau'],
                                    outputs_identical=bool(full) and full['output_sha'] == ref['output_sha'],
                                    native_tau_equal_a3=bool(n0) and n0['tau'] == tpl[dom]['reference']['native']['tau']),
                        rows=[])
            xf = full['tps'] / den if full and den else None
            for cell in ['full'] + [f'k{k}' for k in sorted(C.RANKS)]:
                e = evals.get((s, cell))
                if cell == 'full':
                    row = dict(k='full', params=C.FULL_PARAMS, rel_fro_err=0.0, rel_fro_err_after_bf16=0.0)
                else:
                    rk = fit['ranks'][cell[1:]]
                    assert e is None or e['checkpoint_sha'] == rk['sha256']
                    row = dict(k=int(cell[1:]), params=rk['params'], rel_fro_err=rk['rel_fro_err'],
                               rel_fro_err_after_bf16=rk['rel_fro_err_after_bf16'])
                if e:
                    row.update(tau=e['tau'], tps=e['tps'], x_native=e['tps'] / den if den else None, cap_hits=e['cap_hits'],
                               job=e['job'])
                    row['kept'] = row['x_native'] / xf if xf and row['x_native'] else None
                    row['tau_kept'] = e['tau'] / full['tau'] if full else None
                sess['rows'].append(row)
            ks = sorted(C.RANKS)
            frac = {r['k']: r.get('kept') for r in sess['rows'] if r['k'] != 'full'}
            tfrac = {r['k']: r.get('tau_kept') for r in sess['rows'] if r['k'] != 'full'}
            sess['smallest_k_x_native'] = dict(zip(['any', 'monotone'], smallest(ks, frac)))
            sess['smallest_k_tau'] = dict(zip(['any', 'monotone'], smallest(ks, tfrac)))
            res['sessions'][s] = sess
    (HERE / 'results').mkdir(exist_ok=True)
    tag = '' if campaign == 'a8' else f'_{campaign}'
    (HERE / f'results/a8_results{tag}.json').write_text(json.dumps(res, indent=1) + '\n')
    L = [f'# A8 results: post-hoc rank-k truncation of the learned fc update (generated by aggregate_a8.py, campaign {campaign})', '',
         'Dev split (L1, 64 prompts per target), canonical evaluator, greedy, one timing pass, node08 L40S. One Slurm job (one GPU) '
         'per target and arm: native, untruncated export (k = full), k = 512 ... 8, native. '
         '× native = TPS / mean of the two natives of the same job. Kept = × native_k / × native_full (same job). '
         'τ kept = τ_k / τ_full (deterministic). Params = k·(2560 + 12800); full update = 2560·12800. '
         'Rel. error = ‖ΔM − ΔM_k‖_F / ‖ΔM‖_F (in brackets: after the BF16 cast of F + ΔM_k). '
         'Single-pass timing noise is 1–3% (L1 §2.4), so kept fractions near 0.98 are within noise; τ kept is noise-free.', '']
    for arm in C.ARMS:
        L.append(f'## {ARMN[arm]}')
        L.append('')
        for dom in C.DOMAINS:
            s = res['sessions'][f'{arm}_{dom}']
            fmt = lambda v, f: '—' if v is None else format(v, f)
            n0, n1 = s['native_p0'], s['native_p1']
            L.append(f'### {NAMES[dom]} (`{s["run"]}`)')
            L.append('')
            L.append('| k | Params | Rel. Frobenius error | τ | TPS | × native | Kept (× native) | τ kept |')
            L.append('|---|---:|---|---:|---:|---:|---:|---:|')
            for r in sorted(s['rows'], key=lambda r: (r['k'] == 'full', r['k'] if r['k'] != 'full' else 0)):
                L.append(f'| {r["k"]} | {r["params"] / 1e6:.3f} M | {r["rel_fro_err"]:.3f} [{r["rel_fro_err_after_bf16"]:.3f}] | '
                         f'{fmt(r.get("tau"), ".3f")} | {fmt(r.get("tps"), ".1f")} | {fmt(r.get("x_native"), ".3f")} | '
                         f'{fmt(r.get("kept"), ".3f")} | {fmt(r.get("tau_kept"), ".3f")} |')
            L.append('')
            L.append(f'Native TPS (τ): pass 0 {fmt(n0 and n0["tps"], ".1f")} ({fmt(n0 and n0["tau"], ".3f")}), '
                     f'pass 1 {fmt(n1 and n1["tps"], ".1f")} ({fmt(n1 and n1["tau"], ".3f")}); drift {fmt(s["native_drift"] and 100 * s["native_drift"], "+.1f")}%. '
                     f'Smallest k keeping ≥ 98% of × native: {s["smallest_k_x_native"]["any"]} (every larger k too: {s["smallest_k_x_native"]["monotone"]}); '
                     f'of τ: {s["smallest_k_tau"]["any"]} ({s["smallest_k_tau"]["monotone"]}). '
                     f'Parity with A3 dev (same checkpoint): τ {fmt(s["parity"]["full_tau"], ".4f")} vs {s["parity"]["a3_tau"]:.4f} '
                     f'(equal: {s["parity"]["tau_equal"]}; outputs identical: {s["parity"]["outputs_identical"]}; native τ equal: {s["parity"]["native_tau_equal_a3"]}).')
            L.append('')
        L.append(f'**Smallest k keeping ≥ 98% of the untruncated × native ({ARMN[arm]}):** ' + '; '.join(
            f'{NAMES[d]} {res["sessions"][f"{arm}_{d}"]["smallest_k_x_native"]["any"]}' for d in C.DOMAINS) +
            ' (τ ≥ 98%: ' + '; '.join(f'{NAMES[d]} {res["sessions"][f"{arm}_{d}"]["smallest_k_tau"]["any"]}' for d in C.DOMAINS) + ')')
        L.append('')
    L.append('## Missing or incomplete')
    L.append('')
    L.extend([f'- {m}' for m in missing] or ['- none'])
    (HERE / f'results/A8_RESULTS{tag}.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
