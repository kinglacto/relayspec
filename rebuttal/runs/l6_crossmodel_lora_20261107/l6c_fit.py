#!/usr/bin/env python3
"""L6c fit wrapper (README Amendment A4): drafter-body LoRA r128 behind the paper's seed-42 XAVIER maps, W trained
JOINTLY with the LoRA, AUF, by the paper's own Table 22 loop experiments/dflash_phase2_20260913/t1_sweep/train.py
(unchanged, from its original path).

  python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/l6_crossmodel_lora_20261107/l6c_fit.py \
      --arm {xavier_map_r128_lr1e-4,xavier_map_r128_lr1e-3} [--preflight]

Identical to l6b_fit.py's rectid_map path (same loop, data, CLI recipe, rebinds, export) except the init: there is NO
initializer rebind, so Interface 'fivew' is built by the paper's assets.load_training with interfaces.initial_maps
(seed-42 Xavier, the init of L6 xavier_r128 and of t1o e10_auf). The template recipe is the paper's (no initialization
key, as for the L6 Xavier arms); the 'rebuttal' block names the L6c arm.
  apply_arm_xavier_map: W must equal the paper init; freeze W; inject the paper's body LoRA (PEFT marks only adapters
  trainable); re-enable W; cast trainable parameters to FP32 (W is already FP32). The loop then builds ONE AdamW group
  from every trainable parameter: W and LoRA share LR, warmup/cosine schedule and the clip-1 global norm.
Export: l6_fit.export_full (released drafter tensors + 35 LoRA-merged body weights + the loop's own folded fc.weight).
"""
import copy
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402
import common_l6c as X  # noqa: E402
import l6_fit as F  # noqa: E402  (L6's wrapper: export_full and its HANDLE; importing it has no side effects)


def parse():
    argv = sys.argv[1:]
    if '--arm' not in argv:
        raise SystemExit('usage: l6c_fit.py --arm <arm> [--preflight]')
    arm = argv[argv.index('--arm') + 1]
    extra = [a for a in argv if a not in ('--arm', arm, '--preflight')]
    if extra or arm not in X.ARMS:
        raise SystemExit(f'unknown L6c arm {arm} or unexpected arguments {extra}')
    return arm, '--preflight' in argv


def apply_arm_xavier_map(draft, initial_maps):
    """The only model change of the L6c arm, applied to the paper-built drafter (Interface 'fivew' at the paper's seed-42
    Xavier init): freeze W; inject the paper's body LoRA config; make W trainable again; cast trainable parameters to
    FP32. Returns (LoRA count, map count)."""
    import torch
    from peft import LoraConfig, inject_adapter_in_model
    iface = draft.fc
    expected = initial_maps(iface.ds, iface.dt, 42, device=str(iface.initial.device))
    assert torch.equal(iface.initial, expected), 'paper seed-42 Xavier init expected as Interface.initial'
    assert torch.equal(iface.W.detach(), iface.initial), 'W must start at the initializer'
    iface.W.requires_grad_(False)
    inject_adapter_in_model(LoraConfig(**C.LORA), draft)      # PEFT freezes every non-adapter parameter here
    iface.W.requires_grad_(True)
    for p in draft.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable = [(n, p) for n, p in draft.named_parameters() if p.requires_grad]
    lora = [(n, p) for n, p in trainable if '.lora_' in n]
    other = [(n, p) for n, p in trainable if '.lora_' not in n]
    assert lora and all(p.dtype == torch.float32 for _, p in trainable)
    assert [n for n, _ in other] == ['fc.W'], [n for n, _ in other]
    assert all(p.requires_grad for p in iface.parameters())
    assert torch.equal(iface.W.detach(), iface.initial)
    return sum(p.numel() for _, p in lora), sum(p.numel() for _, p in other)


def setup(arm, preflight):
    a = X.ARMS[arm]
    C.verify_pins('fit')
    X.guard('l6c_fit_preflight_authorized' if preflight else 'l6c_fit_authorized')
    data_key = C.t1o_data_contract()
    contract = X.arm_contract(arm, data_key)
    if not preflight:
        C.require_release(f'fit_{arm}_release.json', contract)
    train = C.load_original(C.T1SWEEP / 'train.py', 'l6c_t1sweep_train')
    import interfaces
    assert Path(interfaces.__file__).resolve() == (C.OLD / 'interfaces.py').resolve(), interfaces.__file__
    initial_maps = interfaces.initial_maps                   # the paper's own (no rebind)
    original_read, original_load = train.read, train.load_training

    def patched_read(path):
        path = Path(path)
        if path == PKG / 'setup/manifest.json':
            value = copy.deepcopy(original_read(C.OLD / 'setup/manifest.json'))
            template = next(f for f in value['fits'] if f['id'] == a['template'])
            template['rebuttal'] = X.rebuttal_block(arm)
            return value
        return original_read(path)

    def release(c, stage):
        if stage != 'train' or c.get('pair') != 'T1' or C.p2digest(c) != C.CONFIG_REVISION:
            raise RuntimeError(f'unexpected release request {stage} for {c.get("pair")}')
        if not preflight:
            C.require_release(f'fit_{arm}_release.json', contract)

    def load_training(c, kind, loss, anchors):
        if (kind, loss, anchors) != ('fivew', 'auf', C.ANCHORS):
            raise RuntimeError('L6c expects the five-map AUF template')
        from interfaces import Interface
        assert interfaces.initial_maps is initial_maps
        wrapper, draft, cfg = original_load(c, kind, loss, anchors)
        assert isinstance(draft.fc, Interface) and draft.fc.kind == 'fivew'
        counts = apply_arm_xavier_map(draft, initial_maps)
        assert counts == (C.BODY_PARAMS, C.INTERFACE_PARAMS), counts
        F.HANDLE.update(draft=draft, iface=draft.fc, cfg=cfg, config=c)
        return wrapper, draft, cfg

    train.R = PKG
    train.read = patched_read
    train.release = release
    train.load_training = load_training
    argv = [str(C.T1SWEEP / 'train.py'), '--config', str(C.CONFIG), '--cell', a['cell'], '--loss', 'auf',
            '--anchors', str(C.ANCHORS), '--epochs', str(C.EPOCHS), '--examples', str(C.N_TRAIN), '--lr', repr(float(a['lr'])),
            '--mse-cache', str(C.DENSE)]
    if preflight:
        argv.append('--preflight')
    rebinds = ['train.R -> package', 'train.read -> original read + rebuttal block', 'train.release -> package gate',
               'train.load_training -> original load_training (paper Xavier W) + W trained jointly + body LoRA r128']
    return train, argv, rebinds, dict(data=data_key, contract=contract)


def main():
    arm, preflight = parse()
    train, argv, rebinds, extra = setup(arm, preflight)
    C.provenance(f"l6c_fit{'_preflight' if preflight else ''}_{arm}",
                 extra=dict(extra, argv=argv, rebinds=rebinds, loop_sha256=C.sha(C.T1SWEEP / 'train.py'),
                            l6c_package=X.package_hashes()))
    sys.argv = argv
    train.main()
    if os.environ.get('LOCAL_RANK', '0') == '0':
        F.export_full(X.run_dir(arm, preflight) / 'export')
        print('L6C_EXPORT_DONE', X.run_dir(arm, preflight))


if __name__ == '__main__':
    main()
