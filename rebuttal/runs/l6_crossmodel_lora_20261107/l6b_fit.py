#!/usr/bin/env python3
"""L6b fit wrapper (README Amendment A3): drafter-body LoRA r128 behind the paper's RECTANGULAR-IDENTITY projection,
W frozen (rectid_*) or trained jointly with the LoRA (rectid_map_*), trained with the paper's T1 output objective (AUF) by
the paper's own Table 22 loop experiments/dflash_phase2_20260913/t1_sweep/train.py (unchanged, from its original path).

  python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/l6_crossmodel_lora_20261107/l6b_fit.py \
      --arm {rectid_r128_lr1e-4,rectid_r128_lr1e-3,rectid_map_r128_lr1e-4,rectid_map_r128_lr1e-3} [--preflight]

Identical to l6_fit.py (same loop, data, CLI recipe, rebinds, export) except the arm transformation:
  * initializer: interfaces.initial_maps -> the paper's identity_maps (experiments/dflash_identity_20260915/train.py,
    pinned; the identity retry's own and only model change), so Interface 'fivew' is built with initial = W = [I 0] per
    stream. The template recipe gains initialization='rectangular_identity' (the identity retry's own tag) and the
    'rebuttal' block names the L6b arm.
  * apply_arm_rectid: freeze W; inject the paper's body LoRA (PEFT marks only adapters trainable); for rectid_map
    re-enable W (order matters, test_cpu.py T13); cast trainable parameters to FP32 (W is already FP32).
    The loop then builds ONE AdamW group from every trainable parameter (its own code): W and LoRA share LR, warmup/cosine
    schedule and the clip-1 global norm.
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
import common_l6b as B  # noqa: E402
import l6_fit as F  # noqa: E402  (L6's wrapper: export_full and its HANDLE; importing it has no side effects)


def parse():
    argv = sys.argv[1:]
    if '--arm' not in argv:
        raise SystemExit('usage: l6b_fit.py --arm <arm> [--preflight]')
    arm = argv[argv.index('--arm') + 1]
    extra = [a for a in argv if a not in ('--arm', arm, '--preflight')]
    if extra or arm not in B.ARMS:
        raise SystemExit(f'unknown L6b arm {arm} or unexpected arguments {extra}')
    return arm, '--preflight' in argv


def apply_arm_rectid(draft, identity_maps, map_trainable):
    """The only model change of an L6b arm, applied to the paper-built drafter whose Interface 'fivew' was constructed
    with the paper's rectangular-identity initializer: keep W at [I 0]; freeze it; inject the paper's body LoRA config;
    (rectid_map) make W trainable again; cast trainable parameters to FP32 (auf32 build). Returns (LoRA count, map count)."""
    import torch
    from peft import LoraConfig, inject_adapter_in_model
    iface = draft.fc
    expected = identity_maps(iface.ds, iface.dt, device=str(iface.initial.device))
    assert torch.equal(iface.initial, expected), 'paper rectangular identity expected as Interface.initial'
    assert torch.equal(iface.W.detach(), iface.initial), 'W must start at the initializer'
    iface.W.requires_grad_(False)
    inject_adapter_in_model(LoraConfig(**C.LORA), draft)      # PEFT freezes every non-adapter parameter here
    iface.W.requires_grad_(bool(map_trainable))
    for p in draft.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable = [(n, p) for n, p in draft.named_parameters() if p.requires_grad]
    lora = [(n, p) for n, p in trainable if '.lora_' in n]
    other = [(n, p) for n, p in trainable if '.lora_' not in n]
    assert lora and all(p.dtype == torch.float32 for _, p in trainable)
    assert [n for n, _ in other] == (['fc.W'] if map_trainable else []), [n for n, _ in other]
    assert all(p.requires_grad == bool(map_trainable) for p in iface.parameters())
    assert torch.equal(iface.W.detach(), iface.initial)
    return sum(p.numel() for _, p in lora), sum(p.numel() for _, p in other)


def setup(arm, preflight):
    a = B.ARMS[arm]
    C.verify_pins('fit')
    B.verify_pins()
    B.guard('l6b_fit_preflight_authorized' if preflight else 'l6b_fit_authorized')
    data_key = C.t1o_data_contract()
    contract = B.arm_contract(arm, data_key)
    if not preflight:
        C.require_release(f'fit_{arm}_release.json', contract)
    train = C.load_original(C.T1SWEEP / 'train.py', 'l6b_t1sweep_train')
    identity_maps = B.identity_initializer()
    import interfaces
    assert Path(interfaces.__file__).resolve() == (C.OLD / 'interfaces.py').resolve(), interfaces.__file__
    interfaces.initial_maps = identity_maps          # = dflash_identity_20260915/train.py main(): the only init change
    original_read, original_load = train.read, train.load_training

    def patched_read(path):
        path = Path(path)
        if path == PKG / 'setup/manifest.json':
            value = copy.deepcopy(original_read(C.OLD / 'setup/manifest.json'))
            template = next(f for f in value['fits'] if f['id'] == a['template'])
            template['recipe'] = dict(template['recipe'], initialization=B.INIT)
            template['rebuttal'] = B.rebuttal_block(arm)
            return value
        return original_read(path)

    def release(c, stage):
        if stage != 'train' or c.get('pair') != 'T1' or C.p2digest(c) != C.CONFIG_REVISION:
            raise RuntimeError(f'unexpected release request {stage} for {c.get("pair")}')
        if not preflight:
            C.require_release(f'fit_{arm}_release.json', contract)

    def load_training(c, kind, loss, anchors):
        if (kind, loss, anchors) != ('fivew', 'auf', C.ANCHORS):
            raise RuntimeError('L6b expects the five-map AUF template')
        from interfaces import Interface
        assert interfaces.initial_maps is identity_maps
        wrapper, draft, cfg = original_load(c, kind, loss, anchors)
        assert isinstance(draft.fc, Interface) and draft.fc.kind == 'fivew'
        counts = apply_arm_rectid(draft, identity_maps, a['map_trainable'])
        assert counts == (C.BODY_PARAMS, C.INTERFACE_PARAMS if a['map_trainable'] else 0), counts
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
    rebinds = ['interfaces.initial_maps -> paper identity_maps (dflash_identity_20260915/train.py)',
               'train.R -> package', 'train.read -> original read + recipe.initialization + rebuttal block',
               'train.release -> package gate',
               'train.load_training -> original load_training + rectangular identity W ' +
               ('trained jointly' if a['map_trainable'] else 'frozen') + ' + body LoRA r128']
    return train, argv, rebinds, dict(data=data_key, contract=contract, initializer=B.verify_pins('fit'))


def main():
    arm, preflight = parse()
    train, argv, rebinds, extra = setup(arm, preflight)
    C.provenance(f"l6b_fit{'_preflight' if preflight else ''}_{arm}",
                 extra=dict(extra, argv=argv, rebinds=rebinds, loop_sha256=C.sha(C.T1SWEEP / 'train.py'),
                            l6b_package=B.package_hashes()))
    sys.argv = argv
    train.main()
    if os.environ.get('LOCAL_RANK', '0') == '0':
        F.export_full(B.run_dir(arm, preflight) / 'export')
        print('L6B_EXPORT_DONE', B.run_dir(arm, preflight))


if __name__ == '__main__':
    main()
