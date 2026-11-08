#!/usr/bin/env python3
"""Independent CPU audit (2 threads, FP64; no GPU) of every L6b fit export (README Amendment A3).

  python rebuttal/runs/l6_crossmodel_lora_20261107/l6b_export_audit.py --arm <L6b arm> [--preflight]

Same checks and comparison rule as l6_export_audit.audit_fit (L1's export_index.compare()/gamma() from the bytes L6 pinned,
534b3998..., now kept by L1 as audit/pre_a3/export_index.py: common_l6b.l1_compare), adapted to the two
L6b arms, plus the initializer:
  summary  complete; 3,072 updates / 8,192 examples (preflight 3 / 8); contract = T1 config revision; cell id, kind/loss,
           recipe (lr, epochs, examples, anchors, initialization = 'rectangular_identity'); rebuttal block of this arm;
           trainable = 36,700,160 LoRA entries (+ 52,428,800 map entries for rectid_map); finite loss history
  params   parameters.pt = the LoRA tensors (FP32, finite) [+ exactly one '...fc.W' tensor (5, 2560, 4096) for rectid_map]
  maps     interface.pt: initial == the paper's identity_maps(2560, 4096) bit-exact; fusion == released fc.weight;
           rectid: maps == initial bit-exact (W frozen); rectid_map: maps == parameters[fc.W] bit-exact; the relative
           change ||W - W0||_F / ||W0||_F is recorded
  export   export/model.safetensors: keys == released drafter file; every tensor except the 35 LoRA targets and fc.weight
           bit-identical; each merge == base + 2 B A in FP64 within the FP32 bound; fc.weight == the loop's own
           export/overrides.safetensors bit-exact and == F_i W_i in FP64 within the bound; rectid: every stream block of
           fc.weight == [F_i | 0] bit-exact (F_i [I 0] is exact in FP32)
Writes audit/export_<arm>[_preflight].json.
"""
import argparse
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402
import common_l6b as B  # noqa: E402
import l6_export_audit as X  # noqa: E402  (L6's audit: fold_check(); importing it has no side effects)


def identity_blocks_check(fc_bf16, fusion_bf16, ds, dt):
    """rectid (frozen [I 0]): the folded fusion must be [F_1 | 0, ..., F_5 | 0] exactly."""
    import torch
    ok = []
    for i, f in enumerate(fusion_bf16.chunk(5, 1)):
        block = fc_bf16[:, i * dt:(i + 1) * dt]
        ok.append(bool(torch.equal(block[:, :ds], f)) and not bool(block[:, ds:].any()))
    return all(ok)


def audit_fit(arm, preflight, compare, gamma, identity_maps):
    import torch
    from safetensors.torch import load_file
    a = B.ARMS[arm]; folder = B.run_dir(arm, preflight)
    s = C.read(folder / 'summary.json')
    cell = s['cell']
    reb = cell.get('rebuttal', {})
    checks = dict(complete=bool(s['complete']) and bool(s['preflight_only']) == preflight,
                  updates=s['updates'] == (3 if preflight else C.UPDATES), examples=s['examples'] == (8 if preflight else C.N_TRAIN),
                  trainable=s['trainable_parameters'] == a['trainable_parameters'], contract=s['contract_sha256'] == C.CONFIG_REVISION,
                  cell_id=cell['id'] == a['cell'], cell_kind=(cell['kind'], cell['loss']) == ('fivew', 'auf'),
                  recipe=(cell['recipe']['lr'], cell['recipe']['epochs'], cell['recipe']['examples'], cell['recipe']['anchors'],
                          cell['recipe'].get('initialization')) == (a['lr'], C.EPOCHS, C.N_TRAIN, C.ANCHORS, B.INIT),
                  rebuttal=reb.get('arm') == arm and reb.get('interface') == a['interface']
                  and reb.get('interface_trainable') is a['map_trainable'] and reb.get('initializer_sha256') == B.PINS[B.IDENTITY_REL],
                  finite_history=all(abs(h['loss']) < float('inf') for h in s['history']))
    params = torch.load(folder / 'parameters.pt', weights_only=True, map_location='cpu')
    lora = {k: v for k, v in params.items() if '.lora_' in k}
    other = {k: v for k, v in params.items() if '.lora_' not in k}
    checks['parameters_lora_count'] = sum(v.numel() for v in lora.values()) == C.BODY_PARAMS
    if a['map_trainable']:
        checks['parameters_map_only_other'] = len(other) == 1 and next(iter(other)).endswith('fc.W') and \
            tuple(next(iter(other.values())).shape) == (5, 2560, 4096)
    else:
        checks['parameters_lora_only'] = not other
    checks['parameters_fp32_finite'] = all(v.dtype == torch.float32 and bool(torch.isfinite(v).all()) for v in params.values())
    iface = torch.load(folder / 'interface.pt', weights_only=True, map_location='cpu')
    base_file = C.ROOT / C.read(C.CONFIG)['source_draft'] / 'model.safetensors'
    base = load_file(str(base_file))
    w0 = identity_maps(2560, 4096)
    checks['initial_is_paper_identity'] = bool(torch.equal(iface['initial'], w0))
    checks['fusion_is_released_fc'] = bool(torch.equal(iface['fusion'], base['fc.weight'].float()))
    maps = iface['maps']
    change = float((maps.double() - w0.double()).norm() / w0.double().norm())
    if a['map_trainable']:
        checks['maps_equal_trained_parameter'] = bool(torch.equal(maps, next(iter(other.values()))))
    else:
        checks['projection_frozen_at_identity'] = bool(torch.equal(maps, iface['initial']))
    export = load_file(str(folder / 'export/model.safetensors'))
    loop = load_file(str(folder / 'export/overrides.safetensors'))
    checks['keys'] = set(export) == set(base)
    checks['fc_equals_loop_export'] = set(loop) == {'fc.weight'} and bool(torch.equal(export['fc.weight'], loop['fc.weight']))
    ok, fold = X.fold_check(compare, gamma, export['fc.weight'], base['fc.weight'], maps)
    checks['fc_fold'] = ok
    if not a['map_trainable']:
        checks['fc_identity_blocks_exact'] = identity_blocks_check(export['fc.weight'], base['fc.weight'], 2560, 4096)
    merged, rows = set(), {}
    for key, A in lora.items():
        if '.lora_A.default.weight' not in key:
            continue
        mod = key.split('.lora_A.default.weight')[0]; Bm = lora[mod + '.lora_B.default.weight']
        target = mod.split('draft_model.', 1)[-1] + '.weight'
        assert target in base and A.shape[0] == Bm.shape[1] == C.LORA['r'], target
        good, info = compare(export[target], base[target].double() + 2.0 * (Bm.double() @ A.double()),
                             gamma(C.LORA['r'] + 2) * (base[target].double().abs() + 2.0 * (Bm.double().abs() @ A.double().abs())))
        rows[target] = info; merged.add(target); checks[f'merge:{target}'] = good
    checks['merged_count'] = len(merged) == 35
    frozen = [k for k in base if k not in merged and k != 'fc.weight']
    checks['frozen_bit_identical'] = all(torch.equal(base[k], export[k]) for k in frozen)
    passed = all(checks.values())
    return dict(passed=passed, target='fit', arm=arm, amendment=B.AMENDMENT, preflight=preflight, checks=checks, fold=fold,
                map_relative_change_from_identity=change, worst_merge=max((r['max_err_over_tol'] for r in rows.values()), default=0.0),
                export_sha256=C.sha(folder / 'export/model.safetensors'), training_seconds=s['training_seconds'],
                first_loss=s['history'][0]['loss'] if s['history'] else None,
                last_loss=s['history'][-1]['loss'] if s['history'] else None, frozen_tensors=len(frozen))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', choices=sorted(B.ARMS), required=True)
    ap.add_argument('--preflight', action='store_true')
    a = ap.parse_args()
    B.guard('l6b_fit_preflight_authorized' if a.preflight else 'l6b_fit_authorized')
    import torch
    torch.set_num_threads(2)
    C.verify_pins('fit')
    identity_maps = B.identity_initializer()
    compare, gamma = B.l1_compare()
    row = audit_fit(a.arm, a.preflight, compare, gamma, identity_maps)
    name = f"export_{a.arm}{'_preflight' if a.preflight else ''}"
    C.write(PKG / 'audit' / f'{name}.json', row)
    print(name, 'PASS' if row['passed'] else 'FAIL', flush=True)
    if not row['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
