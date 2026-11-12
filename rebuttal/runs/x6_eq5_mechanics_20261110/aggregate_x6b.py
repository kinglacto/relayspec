#!/usr/bin/env python3
"""Aggregate X6B (local, CPU) -> results/X6B_RESULTS.json + results/X6B_RESULTS.md (never overwritten: refuses if present
unless --suffix is given).

  aggregate_x6b.py <copy> [--suffix S]
<copy> (= x6b/node_copy): fits/<arm>/{summary.json, instrumentation.json, sha256.txt}, e6/<kind>/{summary.json,
instrumentation.json} (T1o E6 seed-42 reference runs), scale_final.json, scale_dyn.json, evals/<key>/part0.json,
eval_audit.json (keys), gpu_hours.json (optional, from sacct).
"""
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6b as B  # noqa: E402
from aggregate_x6 import run_stats  # noqa: E402

TASKS = ('math', 'gsm', 'code', 'chat')
TN = {'math': 'MATH', 'gsm': 'GSM8K', 'code': 'Code', 'chat': 'Chat'}
LABEL = {'both': 'Eq. 5 (both)', 'fused': 'Fused only', 'perstream': 'Per-stream only'}
LRS = tuple(B.LRS)


def rd(p):
    return json.loads(Path(p).read_text())


def f3(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '—'
    return f'{v:.3g}' if abs(v) < 1e4 else f'{v:.3e}'


def eval_stats(d):
    rows = d['rows']
    acc = sum(sum(r['acceptance_lengths']) for r in rows)
    steps = sum(len(r['acceptance_lengths']) for r in rows)
    toks = sum(len(r['output_ids']) for r in rows)
    sec = sum(r['seconds'] for r in rows)
    return dict(tau=acc / steps, tps=float(np.mean([len(r["output_ids"]) / r["seconds"] for r in rows])), pooled_tps=toks / sec, prompts=len(rows), tokens=toks, seconds=sec, gpu=d.get('gpu_name'),
                complete=d.get('complete'))


def main():
    src = Path(sys.argv[1])
    suffix = sys.argv[sys.argv.index('--suffix') + 1] if '--suffix' in sys.argv else ''
    res = dict(fits={}, dyn={}, evals={}, final_scale=None)
    # ---------------- fits: stability + reproduction of E6
    for arm, a in B.ARMS.items():
        d = src / 'fits' / arm
        if not (d / 'summary.json').is_file():
            res['fits'][arm] = dict(status='missing')
            continue
        s = rd(d / 'summary.json')
        inst = rd(d / 'instrumentation.json')
        r = dict(status='complete' if s.get('complete') else 'incomplete', updates=s.get('updates'),
                 final_loss=s['history'][-1]['loss'], **run_stats(inst, a['kind']))
        if (d / 'sha256.txt').is_file():
            r['export_sha256'] = (d / 'sha256.txt').read_text().split()[0]
        if a['lr_tag'] == '1e-3' and (src / 'e6' / a['kind'] / 'summary.json').is_file():
            e = rd(src / 'e6' / a['kind'] / 'summary.json')
            h1 = {x['step']: x['loss'] for x in s['history']}
            h0 = {x['step']: x['loss'] for x in e['history']}
            common = sorted(set(h1) & set(h0))
            r['e6_reproduction'] = dict(final_loss_rerun=h1[common[-1]], final_loss_e6=h0[common[-1]],
                                        max_abs_diff_history=max(abs(h1[k] - h0[k]) for k in common),
                                        identical_history=all(h1[k] == h0[k] for k in common), n_points=len(common),
                                        export_sha256_e6=(src / 'e6' / a['kind'] / 'sha256.txt').read_text().split()[0]
                                        if (src / 'e6' / a['kind'] / 'sha256.txt').is_file() else None)
            r['e6_reproduction']['export_identical'] = r['e6_reproduction']['export_sha256_e6'] == r.get('export_sha256')
            ie = src / 'e6' / a['kind'] / 'instrumentation.json'
            if ie.is_file():
                r['e6_reproduction']['e6_stats'] = run_stats(rd(ie), a['kind'])
        res['fits'][arm] = r
    # ---------------- scale (Task A)
    fin = rd(src / 'scale_final.json')
    res['final_scale'] = fin
    ls = fin['reference']['ls']['map_fro']
    dyn = rd(src / 'scale_dyn.json') if (src / 'scale_dyn.json').is_file() else dict(fits={})
    cell2arm = {a['cell']: k for k, a in B.ARMS.items()}
    for k, v in dyn['fits'].items():
        arm = cell2arm[v['run']]
        h = v['splits']['heldout_pos']
        res['dyn'].setdefault(arm, {})[v['update']] = dict(
            sum_w=sum(v['map_fro']), sum_fw=sum(v['merged_fro']), w_over_ls=st.median([x / y for x, y in zip(v['map_fro'], ls)]),
            r_med=h['fused']['r']['p50'], r_p1=h['fused']['r']['p1'], r_p99=h['fused']['r']['p99'], cos_med=h['fused']['cos']['p50'],
            pre=h['fused']['pre_err_mean'], scale=h['fused']['scale_part_mean'], dir=h['fused']['dir_part_mean'],
            post=h['fused']['post_err_mean'], per_stream=float(np.mean([p['err_mean'] for p in h['per_stream']])),
            post_code=v['splits']['code']['fused']['post_err_mean'], post_chat=v['splits']['chat']['fused']['post_err_mean'],
            per_stream_code=float(np.mean([p['err_mean'] for p in v['splits']['code']['per_stream']])),
            per_stream_chat=float(np.mean([p['err_mean'] for p in v['splits']['chat']['per_stream']])))
    # ---------------- evals
    keys = rd(src / 'eval_audit.json')['keys'] if (src / 'eval_audit.json').is_file() else {}
    for cell, key in keys.items():
        f = src / 'evals' / key / 'part0.json'
        if f.is_file():
            d = rd(f)
            assert d['key'] == key and d['workers'] == 8 and d['worker'] == 0
            res['evals'][cell] = eval_stats(d)
    res['gpu_hours'] = rd(src / 'gpu_hours.json') if (src / 'gpu_hours.json').is_file() else None
    out_json = PKG / 'results' / f'X6B_RESULTS{suffix}.json'
    out_md = PKG / 'results' / f'X6B_RESULTS{suffix}.md'
    if out_json.exists() or out_md.exists():
        raise SystemExit(f'{out_md} exists; pass --suffix')
    res_small = {k: v for k, v in res.items() if k != 'final_scale'}
    out_json.write_text(json.dumps(res_small, indent=1) + '\n')
    out_md.write_text('\n'.join(report(res, fin)) + '\n')
    print('wrote', out_md)


def report(res, fin):
    L = ['# X6B results: does the per-stream term regularize the map scale? + LR sweep of the three Eq. 5 arms', '',
         'Generated by `aggregate_x6b.py`. Pre-registration: `README.md` A3 (2026-11-11 18:29 IST). Qwen3-8B target <- Qwen3-4B',
         'DFlash drafter (T1), canonical recipe (16,384 trajectories, 25% positions, 6,144 updates, 5% warmup + cosine, clip 1,',
         'global batch 8, 2 GPUs), seed 42 unless stated. Every number is measured; "—" = not available.', '']
    # ---------- Task A final
    ref = fin['reference']
    lsw = ref['ls']['map_fro']
    b42 = fin['fits']['both_s42']['map_fro']
    L += ['## Task A1: map norms and fused scale at the end of training (existing X6 fits; held-out positions, 76,024)', '',
          'LS = per-stream weighted least squares on the in-sample positions (per-stream-term weights, FP64, ridge 1e-6·tr/d).',
          'r = ‖z‖/‖Fy‖ per position, z = Σ_i F_i W_i h_i before RMSNorm. Pre-norm error ‖z−Fy‖²/‖Fy‖² = (r−1)² [scale] + 2r(1−cos)',
          '[direction] (exact; position means). Post-norm error = the fused-context term (drafter input).', '',
          '| Fit | ‖W_i‖_F (streams 1–5) | median ‖W_i‖/‖W_i^LS‖ | median ‖W_i‖/‖W_i^Eq5 s42‖ | median ‖F_iW_i‖/LS | r mean | r median | r p1 | r p99 | median cos(z,Fy) | pre-norm err | scale part | direction part | post-norm err |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    order = [('LS reference', ref['ls']), ('Xavier init (seed 42)', ref['init'])] + \
        [(k, fin['fits'][k]) for k in ('both_s42', 'both_s43', 'both_s44', 'perstream_s42', 'fused_s42', 'fused_s43', 'fused_s44',
                                       'both_sn2048', 'both_sn4096', 'fused_sn2048', 'fused_sn4096')]
    names = {'both_sn2048': 'Eq. 5, 2,048 traj. (768 upd.)', 'both_sn4096': 'Eq. 5, 4,096 traj. (1,536 upd.)',
             'fused_sn2048': 'Fused only, 2,048 traj. (768 upd.)', 'fused_sn4096': 'Fused only, 4,096 traj. (1,536 upd.)'}
    for n, f in order:
        h = f['splits']['heldout_pos']['fused']
        lsr = [st.median([a / b for a, b in zip(f['map_fro'], lsw)]), st.median([a / b for a, b in zip(f['map_fro'], b42)]),
               st.median([a / b for a, b in zip(f['merged_fro'], ref['ls']['merged_fro'])])]
        L.append(f"| {names.get(n, n)} | {' / '.join(f'{x:.1f}' for x in f['map_fro'])} | {lsr[0]:.2f} | {lsr[1]:.2f} | {lsr[2]:.2f} | "
                 f"{h['r']['mean']:.3f} | {h['r']['p50']:.3f} | {h['r']['p1']:.3f} | {h['r']['p99']:.3f} | {h['cos']['p50']:.4f} | "
                 f"{h['pre_err_mean']:.3f} | {h['scale_part_mean']:.3f} | {h['dir_part_mean']:.3f} | {h['post_err_mean']:.3f} |")
    L += ['', 'Per stream (held-out positions): r_i = ‖W_i h_i‖/‖y_i‖, cos_i = cos(W_i h_i, y_i); per-stream error = (r_i−1)² + 2r_i(1−cos_i).', '',
          '| Fit | median r_i (1–5) | median cos_i (1–5) | per-stream error (1–5) | scale part (1–5) |', '|---|---|---|---|---|']
    for n, f in order[:1] + order[2:7]:
        ps = f['splits']['heldout_pos']['per_stream']
        L.append(f"| {n} | {' / '.join(f'{p['r']['p50']:.2f}' for p in ps)} | {' / '.join(f'{p['cos']['p50']:.2f}' for p in ps)} | "
                 f"{' / '.join(f3(p['err_mean']) for p in ps)} | {' / '.join(f3(p['scale_part_mean']) for p in ps)} |")
    L += ['', 'Same quantities off-distribution (S3 paired features; seed 42 fits):', '',
          '| Fit | split | r median | median cos | pre-norm err | scale part | direction part | post-norm err |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for n in ('both_s42', 'perstream_s42', 'fused_s42'):
        for s in ('math', 'gsm', 'code', 'chat'):
            h = fin['fits'][n]['splits'][s]['fused']
            L.append(f"| {n} | {TN[s]} | {h['r']['p50']:.3f} | {h['cos']['p50']:.4f} | {h['pre_err_mean']:.3f} | {h['scale_part_mean']:.3f} | "
                     f"{h['dir_part_mean']:.3f} | {h['post_err_mean']:.3f} |")
    # verdict A-final
    def wls(k):
        return st.median([a / b for a, b in zip(fin['fits'][k]['map_fro'], lsw)])

    def rmed(k):
        return fin['fits'][k]['splits']['heldout_pos']['fused']['r']['p50']
    keep = all(0.67 <= wls(k) <= 1.5 and 0.9 <= rmed(k) <= 1.1 for k in ('both_s42', 'both_s43', 'both_s44', 'perstream_s42'))
    grow = all(wls(k) > 1.5 and not (0.67 <= rmed(k) <= 1.5) for k in ('fused_s42', 'fused_s43', 'fused_s44'))
    split_f = all(fin['fits'][k]['splits']['heldout_pos']['fused']['scale_part_mean'] > .5 * fin['fits'][k]['splits']['heldout_pos']['fused']['pre_err_mean'] for k in ('fused_s42', 'fused_s43', 'fused_s44'))
    split_b = all(fin['fits'][k]['splits']['heldout_pos']['fused']['dir_part_mean'] > .5 * fin['fits'][k]['splits']['heldout_pos']['fused']['pre_err_mean'] for k in ('both_s42', 'both_s43', 'both_s44'))
    verdicts = [('A-final', 'with per-stream term: W/LS in [0.67,1.5] and median r in [0.9,1.1]; fused only: W/LS > 1.5 and median r outside [0.67,1.5]',
                 f"Eq. 5/per-stream {keep}; fused-only {grow}", 'HELD' if keep and grow else 'NOT HELD'),
                ('A-split', 'fused only: scale part > 50% of pre-norm error; Eq. 5: direction part > 50%',
                 f'fused-only {split_f}; Eq. 5 {split_b}', 'HELD' if split_f and split_b else 'NOT HELD')]
    # ---------- Task A dynamics
    dyn = res['dyn']
    if dyn:
        L += ['', '## Task A2: dynamics during training (hooked LR 1e-3 reruns; held-out positions)', '',
              '| Arm | update | Σ‖W_i‖_F | Σ‖F_iW_i‖_F | median ‖W_i‖/LS | r median | r p1 | r p99 | median cos | pre-norm err | scale part | direction part | post-norm (fused) err | per-stream err |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for kind in ('both', 'perstream', 'fused'):
            d = dyn.get(f'{kind}_lr1e-3', {})
            for u in sorted(d):
                v = d[u]
                L.append(f"| {LABEL[kind]} | {u} | {v['sum_w']:.1f} | {v['sum_fw']:.0f} | {v['w_over_ls']:.2f} | {v['r_med']:.3f} | {v['r_p1']:.3f} | "
                         f"{v['r_p99']:.3f} | {v['cos_med']:.4f} | {f3(v['pre'])} | {f3(v['scale'])} | {f3(v['dir'])} | {v['post']:.3f} | {f3(v['per_stream'])} |")
        fd = dyn.get('fused_lr1e-3', {})
        ok_f = all(u in fd for u in (256, 1024, 6144)) and fd[6144]['sum_w'] > fd[1024]['sum_w'] > fd[256]['sum_w'] and \
            abs(math.log(fd[6144]['r_med'])) > abs(math.log(fd[1024]['r_med'])) > abs(math.log(fd[256]['r_med']))
        ok_k = True
        for kind in ('both', 'perstream'):
            d = dyn.get(f'{kind}_lr1e-3', {})
            if not all(u in d for u in (512, 6144)):
                ok_k = False
                continue
            ok_k &= d[6144]['sum_w'] <= 1.25 * d[512]['sum_w'] and d[6144]['sum_w'] >= d[512]['sum_w'] / 1.25
            ok_k &= all(0.9 <= d[u]['r_med'] <= 1.1 for u in d if u >= 512)
        verdicts.append(('A-dyn', 'fused only: Σ‖W‖ and |log median r| rise 256 -> 1,024 -> 6,144; Eq. 5 and per-stream: Σ‖W‖(6,144) within ×1.25 of (512), median r in [0.9,1.1] for every checkpoint ≥ 512',
                         f'fused-only growth {ok_f}; with per-stream term flat {ok_k}', 'HELD' if ok_f and ok_k else 'NOT HELD'))
        L += ['', 'End of training at every LR (update 6,144; held-out positions):', '',
              '| Arm | LR | Σ‖W_i‖_F | median ‖W_i‖/LS | r median | scale part | direction part |', '|---|---|---:|---:|---:|---:|---:|']
        for kind in ('both', 'perstream', 'fused'):
            for t in LRS:
                v = dyn.get(f'{kind}_lr{t}', {}).get(6144)
                if v:
                    L.append(f"| {LABEL[kind]} | {t} | {v['sum_w']:.1f} | {v['w_over_ls']:.2f} | {v['r_med']:.3f} | {f3(v['scale'])} | {f3(v['dir'])} |")
    # ---------- Task B
    fits, ev = res['fits'], res['evals']
    nat = {t: ev.get(f'native:{t}') for t in TASKS}
    L += ['', '## Task B: LR sweep (seed 42; dev = rows[0::8] of each T1 development file, 16 prompts per task; greedy, cap 2,048)', '',
          'Errors: held-out positions at update 6,144 (position means; per-stream = mean over the 5 streams; fused = post-RMSNorm term).',
          'Spikes: rank-0 update loss of the optimized term > 2× median of the previous 100 updates, after update 400. τ = accepted tokens per',
          'verification step incl. bonus, pooled over the 16 prompts. × native = (tokens/s mapped) / (tokens/s native drafter) per task, pooled;',
          'HM = harmonic mean over the 4 tasks. All evaluations on one node (node09) / GPU type.', '']
    if any(nat.values()):
        L += ['Native Qwen3-8B DFlash drafter on the same prompts:', '', '| | ' + ' | '.join(TN[t] for t in TASKS) + ' | geo-mean |',
              '|---|' + '---:|' * 5]
        taus = [nat[t]['tau'] for t in TASKS if nat[t]]
        L.append('| τ native | ' + ' | '.join(f"{nat[t]['tau']:.3f}" if nat[t] else '—' for t in TASKS) + f" | {math.exp(np.mean(np.log(taus))):.3f} |")
        L.append('| tokens/s native | ' + ' | '.join(f"{nat[t]['tps']:.1f}" if nat[t] else '—' for t in TASKS) + ' | |')
        L.append('')
    L += ['| Arm | LR | status | final per-stream err | final fused err | spikes | clipped frac. | ' + ' | '.join(f'τ {TN[t]}' for t in TASKS)
          + ' | τ geo-mean | ' + ' | '.join(f'× native {TN[t]}' for t in TASKS) + ' | × native HM |', '|---|---|---|' + '---:|' * 14]
    best = {}
    for kind in ('both', 'fused', 'perstream'):
        for t in LRS:
            arm = f'{kind}_lr{t}'
            r = fits.get(arm, {})
            v = res['dyn'].get(arm, {}).get(6144)
            e = {k: ev.get(f'{arm}:{k}') for k in TASKS}
            taus = [e[k]['tau'] for k in TASKS if e[k]]
            geo = math.exp(np.mean(np.log(taus))) if len(taus) == 4 else None
            xs = [e[k]['tps'] / nat[k]['tps'] if e[k] and nat[k] else None for k in TASKS]
            hm = 4 / sum(1 / x for x in xs) if all(xs) else None
            if geo is not None and (kind not in best or geo > best[kind][1]):
                best[kind] = (t, geo, hm)
            L.append(f"| {LABEL[kind]} | {t} | {r.get('status', '—')} | {f3(v['per_stream']) if v else '—'} | {f'{v['post']:.3f}' if v else '—'} | "
                     f"{r.get('spikes', '—')} | {f3(r.get('clipped_fraction'))} | " + ' | '.join(f"{e[k]['tau']:.3f}" if e[k] else '—' for k in TASKS)
                     + f" | {f'{geo:.3f}' if geo else '—'} | " + ' | '.join(f'{x:.3f}' if x else '—' for x in xs) + f" | {f'{hm:.3f}' if hm else '—'} |")
    L += ['', 'Each arm at its own best LR (highest τ geo-mean; single seed, 16 prompts per task):', '',
          '| Arm | best LR | τ geo-mean | × native HM |', '|---|---|---:|---:|']
    for kind, (t, g, h) in best.items():
        L.append(f'| {LABEL[kind]} | {t} | {g:.3f} | {f3(h)} |')
    L += ['', 'Stability per fit (rank-0 logs):', '',
          '| Arm | LR | spikes | largest jump | grad-norm median | grad-norm p99 | clipped | per-stream 10% / 50% / end | fused 10% / 50% / end |',
          '|---|---|---:|---:|---:|---:|---:|---|---|']
    for kind in ('both', 'fused', 'perstream'):
        for t in LRS:
            r = fits.get(f'{kind}_lr{t}', {})
            if 'spikes' not in r:
                L.append(f'| {LABEL[kind]} | {t} | {r.get("status", "—")} | | | | | | |')
                continue
            L.append(f"| {LABEL[kind]} | {t} | {r['spikes']} | {f3(r['largest_jump'])} | {f3(r['grad_median'])} | {f3(r['grad_p99'])} | "
                     f"{f3(r['clipped_fraction'])} | {' / '.join(f3(x) for x in r['per_stream_10_50_end'])} | {' / '.join(f3(x) for x in r['fused_10_50_end'])} |")
    L += ['', 'Hook non-interference (LR 1e-3 hooked reruns vs the T1o E6 runs; training-loss history every 10 updates):', '',
          '| Arm | final loss rerun | final loss E6 | max abs. diff. (history) | identical history | export identical | spikes rerun / E6 |',
          '|---|---:|---:|---:|---|---|---|']
    for kind in ('both', 'fused', 'perstream'):
        r = fits.get(f'{kind}_lr1e-3', {}).get('e6_reproduction')
        if r:
            L.append(f"| {LABEL[kind]} | {r['final_loss_rerun']:.6g} | {r['final_loss_e6']:.6g} | {r['max_abs_diff_history']:.3g} | "
                     f"{r['identical_history']} | {r['export_identical']} | {fits[f'{kind}_lr1e-3']['spikes']} / {r.get('e6_stats', {}).get('spikes', '—')} |")
    L += ['', '## Pre-registered verdicts (README A3)', '', '| Rule | criterion | measured | verdict |', '|---|---|---|---|']
    L += [f'| {a} | {b} | {c} | {d} |' for a, b, c, d in verdicts]
    if res.get('gpu_hours'):
        g = res['gpu_hours']
        L += ['', f"GPU-hours (sacct, all X6B jobs): {g['total']:.1f}; wall time {g['wall']}."]
    return L


if __name__ == '__main__':
    main()
