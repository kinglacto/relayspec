#!/usr/bin/env python3
"""Independent CPU audit (2 threads, FP64; no GPU) of an L6d fit export (README Amendment A5).

  python rebuttal/runs/l6_crossmodel_lora_20261107/l6d_export_audit.py --arm <L6d arm> [--preflight]

Same checks and comparison rule as l6_export_audit's lsq branch (L1's export_index.compare()/gamma() from the bytes L6
pinned, via common_l6b.l1_compare), with the map source swapped:
  source   t1o interface.pt and the receipted t1o export have their pinned SHA-256; CPU re-fold of the t1o maps agrees with
           the receipted export on >= 99 % of entries (t1o's audit rule); t1o fusion == released fc.weight
  summary  complete; 3,072 updates / 8,192 examples (preflight 3 / 8); contract = T1 config revision; cell id, kind/loss,
           recipe (lr, epochs, examples, anchors; no initialization key); rebuttal block of this arm (study L6d, frozen,
           gd binding); trainable = 36,700,160 LoRA entries; finite loss history
  params   parameters.pt = the LoRA tensors only (FP32, finite)
  maps     interface.pt: maps == the t1o maps bit-exact (frozen); fusion == released fc.weight
  export   keys == released drafter file; every tensor except the 35 LoRA targets and fc.weight bit-identical; each merge ==
           base + 2 B A in FP64 within the FP32 bound; fc.weight == the loop's own overrides bit-exact and == F_i W_i in FP64
           within the bound; info: fc.weight == the t1o export bit-exact
Writes audit/export_<arm>[_preflight].json.
"""
import argparse
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402
import common_l6b as B  # noqa: E402  (l1_compare only)
import common_l6d as D  # noqa: E402
import l6_export_audit as XA  # noqa: E402  (fold_check)


def audit_fit(arm, preflight, compare, gamma):
    import torch
    from safetensors.torch import load_file
    a = D.ARMS[arm]; folder = D.run_dir(arm, preflight)
    checks = {}
    try:
        D.verify_gd_files(); checks['gd_source_sha256'] = True
    except RuntimeError:
        checks['gd_source_sha256'] = False
    base_file = C.ROOT / C.read(C.CONFIG)['source_draft'] / 'model.safetensors'
    base = load_file(str(base_file))
    src = torch.load(C.ROOT / D.GD_INTERFACE, weights_only=True, map_location='cpu')
    gd_maps = src['maps'].float()
    t1o_fc = load_file(str(C.ROOT / D.GD_EXPORT))['fc.weight']
    refold = torch.cat([f @ m for f, m in zip(src['fusion'].float().chunk(5, 1), gd_maps)], 1).bfloat16()
    refold_exact = float((refold == t1o_fc).float().mean())
    checks['gd_source_refold'] = refold_exact >= D.GD_REFOLD_MIN
    checks['gd_source_fusion_is_released_fc'] = bool(torch.equal(src['fusion'].float(), base['fc.weight'].float()))
    s = C.read(folder / 'summary.json')
    cell = s['cell']; reb = cell.get('rebuttal', {})
    checks.update(complete=bool(s['complete']) and bool(s['preflight_only']) == preflight,
                  updates=s['updates'] == (3 if preflight else C.UPDATES), examples=s['examples'] == (8 if preflight else C.N_TRAIN),
                  trainable=s['trainable_parameters'] == C.BODY_PARAMS, contract=s['contract_sha256'] == C.CONFIG_REVISION,
                  cell_id=cell['id'] == a['cell'], cell_kind=(cell['kind'], cell['loss']) == ('fivew', 'auf'),
                  recipe=(cell['recipe']['lr'], cell['recipe']['epochs'], cell['recipe']['examples'], cell['recipe']['anchors'],
                          'initialization' in cell['recipe']) == (a['lr'], C.EPOCHS, C.N_TRAIN, C.ANCHORS, False),
                  rebuttal=reb.get('arm') == arm and reb.get('interface') == 'gd' and reb.get('interface_trainable') is False
                  and reb.get('study') == 'L6d' and reb.get('gd') == D.GD_BINDING,
                  finite_history=all(abs(h['loss']) < float('inf') for h in s['history']))
    params = torch.load(folder / 'parameters.pt', weights_only=True, map_location='cpu')
    checks['parameters_lora_only'] = all('.lora_' in k for k in params) and sum(v.numel() for v in params.values()) == C.BODY_PARAMS
    checks['parameters_fp32_finite'] = all(v.dtype == torch.float32 and bool(torch.isfinite(v).all()) for v in params.values())
    iface = torch.load(folder / 'interface.pt', weights_only=True, map_location='cpu')
    checks['fusion_is_released_fc'] = bool(torch.equal(iface['fusion'], base['fc.weight'].float()))
    checks['projection_frozen_at_gd_maps'] = bool(torch.equal(iface['maps'].float(), gd_maps))
    export = load_file(str(folder / 'export/model.safetensors'))
    loop = load_file(str(folder / 'export/overrides.safetensors'))
    checks['keys'] = set(export) == set(base)
    checks['fc_equals_loop_export'] = set(loop) == {'fc.weight'} and bool(torch.equal(export['fc.weight'], loop['fc.weight']))
    ok, fold = XA.fold_check(compare, gamma, export['fc.weight'], base['fc.weight'], iface['maps'])
    checks['fc_fold'] = ok
    merged, rows = set(), {}
    for key, A in params.items():
        if '.lora_A.default.weight' not in key:
            continue
        mod = key.split('.lora_A.default.weight')[0]; Bm = params[mod + '.lora_B.default.weight']
        target = mod.split('draft_model.', 1)[-1] + '.weight'
        assert target in base and A.shape[0] == Bm.shape[1] == C.LORA['r'], target
        good, info = compare(export[target], base[target].double() + 2.0 * (Bm.double() @ A.double()),
                             gamma(C.LORA['r'] + 2) * (base[target].double().abs() + 2.0 * (Bm.double().abs() @ A.double().abs())))
        rows[target] = info; merged.add(target); checks[f'merge:{target}'] = good
    checks['merged_count'] = len(merged) == 35
    frozen = [k for k in base if k not in merged and k != 'fc.weight']
    checks['frozen_bit_identical'] = all(torch.equal(base[k], export[k]) for k in frozen)
    passed = all(checks.values())
    return dict(passed=passed, target='fit', arm=arm, amendment=D.AMENDMENT, preflight=preflight, checks=checks, fold=fold,
                gd_source=dict(D.GD_BINDING, refold_exact_fraction=refold_exact,
                               fc_equals_t1o_export_bit_exact=bool(torch.equal(export['fc.weight'], t1o_fc))),
                worst_merge=max((r['max_err_over_tol'] for r in rows.values()), default=0.0),
                export_sha256=C.sha(folder / 'export/model.safetensors'), training_seconds=s['training_seconds'],
                first_loss=s['history'][0]['loss'] if s['history'] else None,
                last_loss=s['history'][-1]['loss'] if s['history'] else None, frozen_tensors=len(frozen))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', choices=sorted(D.ARMS), required=True)
    ap.add_argument('--preflight', action='store_true')
    a = ap.parse_args()
    D.guard('l6d_fit_preflight_authorized' if a.preflight else 'l6d_fit_authorized')
    import torch
    torch.set_num_threads(2)
    C.verify_pins('fit')
    compare, gamma = B.l1_compare()
    row = audit_fit(a.arm, a.preflight, compare, gamma)
    name = f"export_{a.arm}{'_preflight' if a.preflight else ''}"
    C.write(PKG / 'audit' / f'{name}.json', row)
    print(name, 'PASS' if row['passed'] else 'FAIL', flush=True)
    if not row['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
