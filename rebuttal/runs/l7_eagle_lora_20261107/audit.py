#!/usr/bin/env python3
"""L7 machine audits + manual release receipts (local, CPU; reads a read-only node copy).

  python3 -B audit.py --stage gate1   <copy> [--auditor NAME --note TEXT --confirm]
  python3 -B audit.py --stage capture <copy> --domain d [...]
  python3 -B audit.py --stage fitgate <copy> --domain d [...]
  python3 -B audit.py --stage fit     <copy> --arm <arm id> --domain d [...]
  python3 -B audit.py --stage bind_o2 [...]                       (O2: bind L1's dev-selected LRs; local only)

Without --confirm: findings only (dry run). With --auditor/--note/--confirm: receipts in validation/ (L7 wrapper gates) and the
paper-format receipts the unchanged paper code itself requires (capture/validation/<d>_approved.json,
fit/<arm>/validation/<d>.json, eval/<arm>/validation/<d>.json). Receipts are never overwritten.

gate1:   stage receipt (venv versions = ENVIRONMENT.md overlay, EAGLE-3 sha256, compat tree); sources audits (4,096 records,
         KiCad identical to the E2 shards); loadcheck passed; the repro evaluations of the Table 13 math/NanoCoder exports:
         outputs equal to the paper's pass-0 outputs per prompt, tau equal to Table 13, TPS beside Table 13's passes; capture
         gates finite, taps [2,18,33], no generation. -> capture approvals + capture_preflight releases (part A; KiCad when
         its gate exists).
capture: worker summary complete (4,096 examples, generated_tokens 0, taps) -> capture_<d>_release.json (data contract).
fitgate: both gate exports audited (export_<arm>_<d>_gate.json); evaluator preflight complete + posterior audit passed;
         preflight outputs vs the unadapted EAGLE-3 gate outputs (prefix agreement reported, as in the paper's receipts);
         KiCad maps gate vs the E2-subset-43 KiCad gate of eagle_repeats (supervised/OOV counts identical) ->
         fit releases (core arms; O1/O2 arms if their flags are set).
fit:     export audit passed -> evaluation releases (L7 + paper-format) for that arm/domain.
"""
import argparse
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l7 as C  # noqa: E402

EAGLE_REPEATS_KICAD_GATE = PKG / 'data/reference/eagle_repeats_kicad_subset43_gate_summary.json'
NATIVE_GATE = {d: f'experiments/dflash_ready_20260913/measurements/qwen4b_{d}_eagle3_gate_part0.json' for d in C.DOMAINS}


def receipt(path, contract, evidence, a, paper_format=False, extra=None):
    path = Path(path)
    if path.exists():
        old = C.read(path)
        if old.get('contract') == contract:
            print('exists', path.name); return
        raise SystemExit(f'{path} exists with another contract; receipts are never overwritten')
    if not a.confirm:
        print('DRY RUN would write', path.relative_to(PKG), (contract or '')[:16]); return
    assert a.auditor and a.note, '--auditor and --note are required for a manual release'
    C.write(path, dict(passed=True, manual_audit=True, contract=contract, auditor=a.auditor, note=a.note,
                       time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), evidence=evidence,
                       format='paper receipt (read by the unchanged paper code)' if paper_format else 'l7 release', **(extra or {})))
    print('wrote', path.relative_to(PKG))


def measurement(folder, d, workers):
    parts = [C.read(folder / (f'{d}_eagle.json' if workers == 1 else f'{d}_eagle_part{w}.json')) for w in range(workers)]
    assert all(p['complete'] and not p['preflight'] for p in parts) and len({p['export_sha256'] for p in parts}) == 1
    rows = [r for p in parts for r in p['rows']]
    assert len(rows) == 128 and len({r['group_id'] for r in rows}) == 128
    return parts[0], {r['group_id']: r for r in rows}


def stats(rows):
    import statistics as st
    rows = list(rows.values()) if isinstance(rows, dict) else rows
    return dict(tps=st.mean(r['tokens_per_second'] for r in rows),
                tau=sum(r['accepted_new_tokens_upstream'] for r in rows) / sum(r['verification_steps'] for r in rows))


def paper_pass0(d):
    rows = [r for f in C.PAPER_PASS0[d] for r in C.read(C.ROOT / f)['rows']]
    return {r['group_id']: r for r in rows}


def stage_gate1(copy, a):
    C.verify_pins(local=True)
    rec = C.read(copy / 'stage/l7_stage_receipt.json')
    f = dict(venv=all(rec['venv'][k] == v for k, v in C.EAGLE_VERSIONS.items()), eagle=rec['eagle']['files'] == C.EAGLE_FILES,
             compat=rec['compat_tree'] == C.COMPAT_TREE_SHA, loadcheck=C.read(copy / 'audit/loadcheck.json')['passed'])
    for d in C.STAGE_A:
        s = C.read(copy / 'audit' / f'sources_{d}.json'); f[f'sources_{d}'] = s['records'] == 4096 and len(s['shard_sha256']) == 128
        head, got = measurement(copy / 'repro/pass0/measurements', d, 1)
        ref = paper_pass0(d)
        same = sum(got[g]['output_ids'] == ref[g]['output_ids'] for g in ref)
        st_got, st_ref = stats(got), stats(ref)
        f[f'repro_{d}'] = dict(outputs_equal=f'{same}/128', tau=st_got['tau'], paper_tau=st_ref['tau'], tps=st_got['tps'],
                               table13_passes=C.read(C.ROOT / 'experiments/eagle_seed42_passes_20260925/summary.json')[d]['passes'],
                               export_sha256=head['export_sha256'], cap=head['cap'])
        f[f'repro_{d}_ok'] = same == 128 and abs(st_got['tau'] - st_ref['tau']) < 1e-12 and head['export_sha256'] == C.SEED42_FILES[f'runs/{d}/export/model.safetensors']
    gates = {}
    for d in C.DOMAINS:
        g = copy / 'capture/validation' / d / 'summary.json'
        if g.exists():
            s = C.read(g)
            gates[d] = s['complete'] and s['hidden_tuple_indices'] == [2, 18, 33] and s['generated_tokens'] == 0 and \
                s['sampling_fraction'] == 1.0 and s['segment'] == 'prompt_response'
    f['capture_gates'] = gates
    ok = all(v for k, v in f.items() if isinstance(v, bool)) and all(gates.values())
    print('GATE1', 'PASS' if ok else 'FAIL'); print(f)
    if not ok:
        raise SystemExit(1)
    for d in gates:
        receipt(PKG / 'capture/validation' / f'{d}_approved.json', None, dict(stage='gate1', capture_gate=True), a, paper_format=True)
        receipt(PKG / 'validation' / f'capture_preflight_{d}_release.json', None, dict(stage='gate1'), a)


def stage_capture(copy, d, a):
    w = C.read(copy / 'capture/paired' / d / 'worker_0.json')
    ok = w['complete'] and w['examples'] == 4096 and w['workers'] == 1 and w['generated_tokens'] == 0 and \
        w['hidden_tuple_indices'] == [2, 18, 33] and w['sampling_fraction'] == 1.0
    if not ok:
        raise SystemExit(f'capture incomplete: {w}')
    key = C.digest(dict(worker={k: v for k, v in w.items() if 'seconds' not in k},
                        sources=C.read(copy / 'audit' / f'sources_{d}.json')['shard_sha256']))
    receipt(PKG / 'validation' / f'capture_{d}_release.json', key, dict(stage='capture', domain=d), a)


def fit_pairs(d):
    pol = C.policy()
    out = [('maps', d), ('lora_r128', d)] + ([('lora_r302', d)] if pol.get('o1_equal_params_authorized') else [])
    b = PKG / 'validation/o2_lr_binding.json'
    if pol.get('o2_l1_lr_authorized') and b.exists():
        out += [tuple(x) for x in C.read(b)['pairs'] if x[1] == d]
    return out


def stage_fitgate(copy, d, a):
    f = {}
    native = {r['group_id']: r['output_ids'] for r in C.read(C.ROOT / NATIVE_GATE[d])['rows']}
    for aid in ('maps', 'lora_r128'):
        f[f'export_{aid}'] = C.read(copy / 'audit' / f'export_{aid}_{d}_gate.json')['passed']
        pf = C.read(copy / 'fit' / aid / 'validation_eval' / f'{d}_eagle.json')
        post = C.read(copy / 'fit' / aid / 'validation_eval' / f'{d}_posterior_audit.json')
        agree = [r['output_ids'] == native.get(r['group_id'], [])[:len(r['output_ids'])] for r in pf['rows']]
        f[f'preflight_{aid}'] = dict(complete=pf['complete'] and pf['preflight'] and pf['cap'] == 64, posterior=post['passed'],
                                     prefix_agreement=f'{sum(agree)}/{len(agree)}')
    if d == 'kicad':
        ours, ref = C.read(copy / 'fit/maps/gate/kicad/summary.json'), C.read(EAGLE_REPEATS_KICAD_GATE)
        f['kicad_replication'] = dict(supervised=[h['supervised'] for h in ours['history']] == [h['supervised'] for h in ref['history']],
                                      oov=[h['oov'] for h in ours['history']] == [h['oov'] for h in ref['history']],
                                      loss_delta=[h['mean_example_loss'] - r['mean_example_loss'] for h, r in zip(ours['history'], ref['history'])])
    ok = all(f[f'export_{x}'] for x in ('maps', 'lora_r128')) and all(f[f'preflight_{x}']['complete'] and f[f'preflight_{x}']['posterior']
                                                                     for x in ('maps', 'lora_r128'))
    print('FITGATE', d, 'PASS' if ok else 'FAIL'); print(f)
    if not ok:
        raise SystemExit(1)
    cap = C.capture_contract(d)
    for aid, dd in fit_pairs(d):
        receipt(PKG / 'validation' / f'fit_{aid}_{dd}_release.json', C.fit_contract(aid, dd, cap), dict(stage='fitgate', findings=f), a)
        receipt(C.fit_dir(aid) / 'validation' / f'{dd}.json', None, dict(stage='fitgate', l7_release=f'fit_{aid}_{dd}_release.json'),
                a, paper_format=True)


def stage_fit(copy, aid, d, a):
    r = C.read(copy / 'audit' / f'export_{aid}_{d}.json')
    if not r['passed']:
        raise SystemExit(f'export audit failed: {r["checks"]}')
    contract = C.digest(dict(arm=aid, domain=d, export_sha256=r['export_sha256'], passes=C.PASSES[d]))
    receipt(PKG / 'validation' / f'eval_{aid}_{d}_release.json', contract, dict(stage='fit', export_audit=r), a,
            extra=dict(export_sha256=r['export_sha256']))
    receipt(PKG / 'eval' / aid / 'validation' / f'{d}.json', None, dict(stage='fit', export_sha256=r['export_sha256']), a, paper_format=True)


def stage_bind_o2(a):
    sel = C.read(C.L1 / 'selection.json')['chosen']
    lrs = {'3e-5': 3e-5, '1e-4': 1e-4, '3e-4': 3e-4, '1e-3': 1e-3}
    pairs = [[C.arm_id(arm, lrs[sel[kind][d]]), d] for arm, kind in C.O2_KINDS.items() for d in C.DOMAINS
             if sel.get(kind, {}).get(d) and lrs[sel[kind][d]] != C.PAPER_LR]
    path = PKG / 'validation/o2_lr_binding.json'
    if path.exists():
        assert C.read(path)['pairs'] == pairs; print('exists'); return
    if a.confirm:
        C.write(path, dict(pairs=pairs, l1_selection_sha256=C.sha(C.L1 / 'selection.json'), rule='O2: arm at its DFlash analogue\'s L1 dev-selected LR'))
    print('O2 pairs', pairs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['gate1', 'capture', 'fitgate', 'fit', 'bind_o2'])
    ap.add_argument('copy', nargs='?'); ap.add_argument('--domain', choices=C.DOMAINS); ap.add_argument('--arm')
    ap.add_argument('--auditor'); ap.add_argument('--note'); ap.add_argument('--confirm', action='store_true')
    a = ap.parse_args(); copy = Path(a.copy) if a.copy else None
    if a.stage == 'gate1':
        stage_gate1(copy, a)
    elif a.stage == 'capture':
        stage_capture(copy, a.domain, a)
    elif a.stage == 'fitgate':
        stage_fitgate(copy, a.domain, a)
    elif a.stage == 'fit':
        stage_fit(copy, a.arm, a.domain, a)
    else:
        stage_bind_o2(a)


if __name__ == '__main__':
    main()
