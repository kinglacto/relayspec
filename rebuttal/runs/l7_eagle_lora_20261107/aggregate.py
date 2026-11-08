#!/usr/bin/env python3
"""L7 results (CPU; local read-only node copy). Writes results.json and results.md.

  python3 -B aggregate.py <copy>

Per (arm, domain): every timing pass of the Table 13 evaluator (eval/<arm>/pass<P>/measurements), throughput = mean
per-request tokens/s, tau = pooled accepted tokens / verification steps (upstream counter), exactly as Table 13 /
eagle_seed42_passes/aggregate.py; outputs equal across passes. x unadapted = mean throughput over passes / the saved
unadapted EAGLE-3 control (Table 13's denominator, single pass); tau ratio likewise. Also: the maps refit vs Table 13
(replication on the subset-43 data), outputs identical to the unadapted control (lossless greedy check, informational),
HM over domains of x unadapted per arm.
Pre-registered reading (README 3.5): per domain, drafter LoRA "matches" maps if both |TPS_lora / TPS_maps - 1| <= 0.02
and |tau_lora / tau_maps - 1| <= 0.02; otherwise maps "lead" or "trail". Every planned cell is reported.
"""
import json
import statistics as st
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l7 as C  # noqa: E402
from audit import measurement, stats  # noqa: E402


def control(d):
    rows = C.read(C.ROOT / C.CONTROL[d])['rows']
    return stats(rows), {r['group_id']: r['output_ids'] for r in rows}


def main():
    copy = Path(sys.argv[1])
    C.verify_pins(local=True)
    out, issues = dict(cells={}, summary={}, reading={}), []
    for d in C.DOMAINS:
        ctrl, ctrl_out = control(d)
        out.setdefault('control', {})[d] = ctrl
        for aid_dir in sorted((copy / 'eval').glob('*')):
            aid = aid_dir.name
            passes = []
            for p in C.PASSES[d] + C.O3_PASSES.get(d, []):
                folder = aid_dir / f'pass{p}' / 'measurements'
                try:
                    head, rows = measurement(folder, d, C.WORKERS[d])
                except FileNotFoundError:
                    if p in C.PASSES[d]:
                        issues.append(f'{aid}/{d}: pass {p} missing')
                    continue
                passes.append((p, head, rows))
            if not passes:
                continue
            r0 = passes[0][2]
            per = [dict(timing_pass=p, export_sha256=h['export_sha256'], cap=h['cap'], **stats(rows),
                        outputs_equal_pass0=sum(r0[g]['output_ids'] == rows[g]['output_ids'] for g in rows)) for p, h, rows in passes]
            if len({x['export_sha256'] for x in per}) != 1:
                issues.append(f'{aid}/{d}: export differs across passes')
            tps = st.mean(x['tps'] for x in per)
            out['cells'][f'{aid}/{d}'] = dict(passes=per, tps_mean=tps, tps_sd=st.stdev([x['tps'] for x in per]) if len(per) > 1 else None,
                                             tau=per[0]['tau'], x_unadapted=tps / ctrl['tps'], tau_ratio=per[0]['tau'] / ctrl['tau'],
                                             outputs_equal_unadapted=sum(ctrl_out.get(g) == r0[g]['output_ids'] for g in r0))
        m, lo = out['cells'].get(f'maps/{d}'), out['cells'].get(f'lora_r128/{d}')
        if m:
            t = C.TABLE13[d]
            out.setdefault('replication', {})[d] = dict(maps_refit_x_unadapted=m['x_unadapted'], table13_ratio=t['ratio'],
                                                       maps_refit_tau=m['tau'], table13_tau=t['tau_maps'])
        for aid in [k.split('/')[0] for k in out['cells'] if k.endswith(f'/{d}') and not k.startswith('maps/')]:
            lo = out['cells'][f'{aid}/{d}']
            if m:
                rt, rtau = lo['tps_mean'] / m['tps_mean'] - 1, lo['tau'] / m['tau'] - 1
                out['reading'][f'{aid} vs maps / {d}'] = dict(tps_rel=rt, tau_rel=rtau, verdict='matches' if abs(rt) <= C.BAND and abs(rtau) <= C.BAND
                                                              else ('maps lead' if rt < 0 else 'maps trail'))
    arms = sorted({k.split('/')[0] for k in out['cells']})
    for aid in arms:
        xs = [out['cells'][f'{aid}/{d}']['x_unadapted'] for d in C.DOMAINS if f'{aid}/{d}' in out['cells']]
        if len(xs) == len(C.DOMAINS):
            out['summary'][aid] = dict(hm_x_unadapted=len(xs) / sum(1 / x for x in xs))
    out['issues'] = issues
    C.write(PKG / 'results.json', out)
    lines = ['# L7 results (EAGLE-3, Qwen3-4B LoRA targets, E2 subset 43, Table 13 evaluator)', '',
             '| Arm | ' + ' | '.join(f'{d} TPS | {d} x unadapted | {d} tau' for d in C.DOMAINS) + ' | HM x unadapted |',
             '|---|' + '---:|' * (3 * len(C.DOMAINS) + 1)]
    for aid in arms:
        vals = []
        for d in C.DOMAINS:
            c = out['cells'].get(f'{aid}/{d}')
            vals += [f"{c['tps_mean']:.2f}", f"{c['x_unadapted']:.2f}", f"{c['tau']:.3f}"] if c else ['--'] * 3
        s = out['summary'].get(aid)
        lines.append(f'| {aid} | ' + ' | '.join(vals) + f" | {s['hm_x_unadapted']:.3f} |" if s else f'| {aid} | ' + ' | '.join(vals) + ' | -- |')
    lines += ['', 'Unadapted control (saved, Table 13 denominator): ' +
              ', '.join(f"{d} {v['tps']:.2f} TPS / tau {v['tau']:.3f}" for d, v in out['control'].items()),
              'Table 13 (seed-42 maps, 3 passes): ' + ', '.join(f"{d} {v['ratio']:.2f}x / tau {v['tau_maps']:.3f}" for d, v in C.TABLE13.items()),
              '', '## Pre-registered reading', ''] + [f"- {k}: {v['verdict']} (TPS {v['tps_rel']:+.3f}, tau {v['tau_rel']:+.3f})"
                                                     for k, v in sorted(out['reading'].items())]
    lines += ['', '## Issues', ''] + ([f'- {i}' for i in issues] or ['- none'])
    (PKG / 'results.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(out['summary'], indent=1), issues)


if __name__ == '__main__':
    main()
