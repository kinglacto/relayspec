#!/usr/bin/env python3
"""Independent CPU audit (2 threads, FP64) of an L7 EAGLE-3 fit export.

  python rebuttal/runs/l7_eagle_lora_20261107/l7_export_audit.py --arm <arm id> --domain d [--gate]

Both arms: summary complete for the arm (examples 4,096 / 16 gate, one epoch, lr, world size 2 / 1, seed 42, the paper's
loss/reduction text, trainable parameters, finite history); export keys == the released EAGLE-3 file's keys; config ==
released config.
maps: every tensor except fc.weight bit-identical to the released file; fc.weight == BF16([F_1 W_1, F_2 W_2, F_3 W_3])
      recomputed in FP64 from mapper.pt within the FP32 forward-error bound (L1 export_index.compare, Amendment A2).
lora: fc.weight and every non-LoRA tensor bit-identical; adapter.pt holds exactly the 7 midlayer LoRA pairs (FP32, finite,
      rank r, count = arm params); each merged weight == base + 2 * B A in FP64 within the bound.
Writes audit/export_<arm>_<d>[_gate].json (with the export sha256 bound into the evaluation release).
"""
import argparse
import importlib.util
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l7 as C  # noqa: E402

L1_EXPORT_INDEX = ('rebuttal/runs/l1_lora_sweep_20261107/export_index.py',
                   '534b3998cc78d5b76e764418ca3e5167f84121c9fe4cc68ac7a21dddcacf59cf')
PAPER_LOSS = ('custom EAGLE autoregressive AUF, first error inclusive, eight-step path, 32 anchors; OOV first-error '
              'terminates path with no trainable CE term')


def l1_compare():
    path = C.ROOT / L1_EXPORT_INDEX[0]
    assert C.sha(path) == L1_EXPORT_INDEX[1], 'L1 export_index.py changed'
    spec = importlib.util.spec_from_file_location('l1_export_index_for_l7', path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    while str(PKG) in sys.path:
        sys.path.remove(str(PKG))
    sys.path.insert(0, str(PKG))
    return mod.compare, mod.gamma


def audit(aid, d, gate):
    import torch
    from safetensors.torch import load_file
    compare, gamma = l1_compare()
    a = C.ARMS[C.base_arm(aid)]
    folder = C.fit_dir(aid) / ('gate' if gate else 'runs') / d
    s = C.read(folder / 'summary.json')
    eagle = C.ROOT / C.read(C.READY / 'setup/qwen4b.json')['eagle']
    base, export = load_file(str(eagle / 'model.safetensors')), load_file(str(folder / 'export/model.safetensors'))
    checks = dict(summary=(s['domain'], s['gate'], s['examples'], s['epochs'], s['world_size'], s['seed'], s['loss'],
                           s['reduction']) == (d, gate, 16 if gate else 4096, 1, 1 if gate else 2, 42, PAPER_LOSS,
                                               'equal-example mean; global batch8'),
                  lr=abs(s['lr'] - C.lr_of(aid)) < 1e-15, trainable=s['trainable_parameters'] == a['params'],
                  history=all(abs(h['mean_example_loss']) < float('inf') for h in s['history']),
                  steps=s['history'][-1]['step'] == (2 if gate else 512),
                  keys=set(export) == set(base), config=(folder / 'export/config.json').read_bytes() == (eagle / 'config.json').read_bytes())
    changed, info = set(), {}
    if a['kind'] == 'maps':
        m = torch.load(folder / 'mapper.pt', weights_only=True, map_location='cpu')['maps'].double()
        f = base['fc.weight'].double()
        pieces = [fi @ w for fi, w in zip(f.chunk(3, 1), m)]
        bounds = [gamma(fi.shape[1]) * (fi.abs() @ w.abs()) for fi, w in zip(f.chunk(3, 1), m)]
        checks['fc_fold'], info['fc.weight'] = compare(export['fc.weight'], torch.cat(pieces, 1), torch.cat(bounds, 1))
        changed.add('fc.weight')
        checks['initializer'] = s['initializer'] == 'identity'
    else:
        ad = torch.load(folder / 'adapter.pt', weights_only=True, map_location='cpu')
        lora = ad['lora']
        checks['adapter'] = ad['config'] == C.lora_config(a['rank']) and sum(v.numel() for v in lora.values()) == a['params'] \
            and all(v.dtype == torch.float32 and bool(torch.isfinite(v).all()) for v in lora.values())
        for key, A in lora.items():
            if '.lora_A.default.weight' not in key:
                continue
            mod = key.split('.lora_A.default.weight')[0]; B = lora[mod + '.lora_B.default.weight']; target = mod + '.weight'
            assert target in base and A.shape[0] == B.shape[1] == a['rank'], target
            scale = 2.0   # alpha / r
            checks[f'merge:{target}'], info[target] = compare(
                export[target], base[target].double() + scale * (B.double() @ A.double()),
                gamma(a['rank'] + 2) * (base[target].double().abs() + scale * (B.double().abs() @ A.double().abs())))
            changed.add(target)
        checks['merged_count'] = len(changed) == len(C.LORA_TARGETS)
        checks['arm'] = s.get('arm') == aid and s['initializer'].startswith('peft LoRA default init')
    frozen = [k for k in base if k not in changed]
    checks['frozen_bit_identical'] = all(torch.equal(base[k], export[k]) for k in frozen)
    return dict(passed=all(checks.values()), arm=aid, domain=d, gate=gate, checks=checks,
                worst=max((v['max_err_over_tol'] for v in info.values()), default=0.0),
                export_sha256=C.sha(folder / 'export/model.safetensors'), training_seconds=s['training_seconds'],
                first_loss=s['history'][0]['mean_example_loss'], last_loss=s['history'][-1]['mean_example_loss'],
                supervised=s['history'][-1].get('supervised'), oov=s['history'][-1].get('oov'))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--domain', choices=C.DOMAINS, required=True)
    ap.add_argument('--gate', action='store_true'); a = ap.parse_args()
    base = C.base_arm(a.arm)
    C.guard('fit_preflight_authorized' if a.gate else 'fit_authorized', C.domain_flags(a.domain) +
            ((C.ARMS[base]['flag'],) if C.ARMS[base]['flag'] else ()))
    import torch
    torch.set_num_threads(2)
    row = audit(a.arm, a.domain, a.gate)
    name = f"export_{a.arm}_{a.domain}{'_gate' if a.gate else ''}"
    C.write(PKG / 'audit' / f'{name}.json', row)
    print(name, 'PASS' if row['passed'] else 'FAIL', row['checks'])
    if not row['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
