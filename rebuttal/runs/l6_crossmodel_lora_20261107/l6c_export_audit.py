#!/usr/bin/env python3
"""Independent CPU audit (2 threads, FP64; no GPU) of an L6c fit export (README Amendment A4).

  python rebuttal/runs/l6_crossmodel_lora_20261107/l6c_export_audit.py --arm <L6c arm> [--preflight]

Same checks and comparison rule as l6b_export_audit (L1's export_index.compare()/gamma() from the bytes L6 pinned, via
common_l6b.l1_compare), adapted to the Xavier init:
  summary  complete; 3,072 updates / 8,192 examples (preflight 3 / 8); contract = T1 config revision; cell id, kind/loss,
           recipe (lr, epochs, examples, anchors; no initialization key = the paper template); rebuttal block of this arm;
           trainable = 36,700,160 LoRA + 52,428,800 map entries; finite loss history
  params   parameters.pt = the LoRA tensors (FP32, finite) + exactly one '...fc.W' tensor (5, 2560, 4096)
  maps     interface.pt: initial bit-identical to the 'initial' of L6 xavier_r128_lr1e-3 and t1o e10_auf_lr1e-3 (same paper
           GPU Xavier init, seed 42); fusion == released fc.weight; maps == parameters[fc.W] bit-exact; ||W-W0||/||W0||
  export   export/model.safetensors: keys == released drafter file; every tensor except the 35 LoRA targets and fc.weight
           bit-identical; each merge == base + 2 B A in FP64 within the FP32 bound; fc.weight == the loop's own
           export/overrides.safetensors bit-exact and == F_i W_i in FP64 within the bound
Writes audit/export_<arm>[_preflight].json.
"""
import argparse
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402
import common_l6b as B  # noqa: E402  (l1_compare only)
import common_l6c as X  # noqa: E402
import l6_export_audit as XA  # noqa: E402  (fold_check)


def audit_fit(arm, preflight, compare, gamma):
    import torch
    from safetensors.torch import load_file
    a = X.ARMS[arm]; folder = X.run_dir(arm, preflight)
    s = C.read(folder / 'summary.json')
    cell = s['cell']
    reb = cell.get('rebuttal', {})
    checks = dict(complete=bool(s['complete']) and bool(s['preflight_only']) == preflight,
                  updates=s['updates'] == (3 if preflight else C.UPDATES), examples=s['examples'] == (8 if preflight else C.N_TRAIN),
                  trainable=s['trainable_parameters'] == a['trainable_parameters'], contract=s['contract_sha256'] == C.CONFIG_REVISION,
                  cell_id=cell['id'] == a['cell'], cell_kind=(cell['kind'], cell['loss']) == ('fivew', 'auf'),
                  recipe=(cell['recipe']['lr'], cell['recipe']['epochs'], cell['recipe']['examples'], cell['recipe']['anchors'],
                          'initialization' in cell['recipe']) == (a['lr'], C.EPOCHS, C.N_TRAIN, C.ANCHORS, False),
                  rebuttal=reb.get('arm') == arm and reb.get('interface') == a['interface'] and reb.get('interface_trainable') is True
                  and reb.get('study') == 'L6c',
                  finite_history=all(abs(h['loss']) < float('inf') for h in s['history']))
    params = torch.load(folder / 'parameters.pt', weights_only=True, map_location='cpu')
    lora = {k: v for k, v in params.items() if '.lora_' in k}
    other = {k: v for k, v in params.items() if '.lora_' not in k}
    checks['parameters_lora_count'] = sum(v.numel() for v in lora.values()) == C.BODY_PARAMS
    checks['parameters_map_only_other'] = len(other) == 1 and next(iter(other)).endswith('fc.W') and \
        tuple(next(iter(other.values())).shape) == (5, 2560, 4096)
    checks['parameters_fp32_finite'] = all(v.dtype == torch.float32 and bool(torch.isfinite(v).all()) for v in params.values())
    iface = torch.load(folder / 'interface.pt', weights_only=True, map_location='cpu')
    base_file = C.ROOT / C.read(C.CONFIG)['source_draft'] / 'model.safetensors'
    base = load_file(str(base_file))
    w0 = iface['initial']
    for name, rel in X.INIT_REFERENCES.items():
        ref = torch.load(C.ROOT / rel, weights_only=True, map_location='cpu', mmap=True)
        checks[f'initial_equals:{name}'] = bool(torch.equal(w0, ref['initial']))
        del ref
    checks['fusion_is_released_fc'] = bool(torch.equal(iface['fusion'], base['fc.weight'].float()))
    maps = iface['maps']
    change = float((maps.double() - w0.double()).norm() / w0.double().norm())
    checks['maps_equal_trained_parameter'] = bool(torch.equal(maps, next(iter(other.values()))))
    checks['maps_moved'] = change > 0
    export = load_file(str(folder / 'export/model.safetensors'))
    loop = load_file(str(folder / 'export/overrides.safetensors'))
    checks['keys'] = set(export) == set(base)
    checks['fc_equals_loop_export'] = set(loop) == {'fc.weight'} and bool(torch.equal(export['fc.weight'], loop['fc.weight']))
    ok, fold = XA.fold_check(compare, gamma, export['fc.weight'], base['fc.weight'], maps)
    checks['fc_fold'] = ok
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
    return dict(passed=passed, target='fit', arm=arm, amendment=X.AMENDMENT, preflight=preflight, checks=checks, fold=fold,
                map_relative_change_from_init=change, worst_merge=max((r['max_err_over_tol'] for r in rows.values()), default=0.0),
                export_sha256=C.sha(folder / 'export/model.safetensors'), training_seconds=s['training_seconds'],
                first_loss=s['history'][0]['loss'] if s['history'] else None,
                last_loss=s['history'][-1]['loss'] if s['history'] else None, frozen_tensors=len(frozen))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', choices=sorted(X.ARMS), required=True)
    ap.add_argument('--preflight', action='store_true')
    a = ap.parse_args()
    X.guard('l6c_fit_preflight_authorized' if a.preflight else 'l6c_fit_authorized')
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
