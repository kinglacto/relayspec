#!/usr/bin/env python3
"""L6d fit wrapper (README Amendment A5): drafter-body LoRA r128 behind the RelaySpec gradient-descent maps of t1o cell
T1_mse25_n8192_e3_lr0.001 (= ref:e10_mse25_lr1e-3), FROZEN, AUF, by the paper's own Table 22 loop
experiments/dflash_phase2_20260913/t1_sweep/train.py (unchanged, from its original path).

  python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/l6_crossmodel_lora_20261107/l6d_fit.py \
      --arm {gd_r128_lr1e-4,gd_r128_lr1e-3} [--preflight]

Identical to l6_fit.py's lsq path except the map source: the loop's rebinds (R, read + rebuttal block, release gate,
load_training) are the same, and the model change is L6's own l6_fit.apply_arm(draft, maps) (imported unchanged): W = the
given maps, W frozen, the paper's body LoRA r128 injected, LoRA in FP32. The maps are t1o's interface.pt['maps'], loaded
only after both pinned SHA-256 (interface.pt and the receipted export) match. Export: l6_fit.export_full.
"""
import copy
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402
import common_l6d as D  # noqa: E402
import l6_fit as F  # noqa: E402  (L6's wrapper: apply_arm, export_full and HANDLE; importing it has no side effects)


def parse():
    argv = sys.argv[1:]
    if '--arm' not in argv:
        raise SystemExit('usage: l6d_fit.py --arm <arm> [--preflight]')
    arm = argv[argv.index('--arm') + 1]
    extra = [a for a in argv if a not in ('--arm', arm, '--preflight')]
    if extra or arm not in D.ARMS:
        raise SystemExit(f'unknown L6d arm {arm} or unexpected arguments {extra}')
    return arm, '--preflight' in argv


def setup(arm, preflight):
    a = D.ARMS[arm]
    C.verify_pins('fit')
    D.guard('l6d_fit_preflight_authorized' if preflight else 'l6d_fit_authorized')
    data_key = C.t1o_data_contract()
    contract = D.arm_contract(arm, data_key)
    if not preflight:
        C.require_release(f'fit_{arm}_release.json', contract)
    gd_files = D.verify_gd_files()
    train = C.load_original(C.T1SWEEP / 'train.py', 'l6d_t1sweep_train')
    original_read, original_load = train.read, train.load_training

    def patched_read(path):
        path = Path(path)
        if path == PKG / 'setup/manifest.json':
            value = copy.deepcopy(original_read(C.OLD / 'setup/manifest.json'))
            template = next(f for f in value['fits'] if f['id'] == a['template'])
            template['rebuttal'] = D.rebuttal_block(arm)
            return value
        return original_read(path)

    def release(c, stage):
        if stage != 'train' or c.get('pair') != 'T1' or C.p2digest(c) != C.CONFIG_REVISION:
            raise RuntimeError(f'unexpected release request {stage} for {c.get("pair")}')
        if not preflight:
            C.require_release(f'fit_{arm}_release.json', contract)

    def load_training(c, kind, loss, anchors):
        if (kind, loss, anchors) != ('fivew', 'auf', C.ANCHORS):
            raise RuntimeError('L6d expects the five-map AUF template')
        import torch
        from interfaces import Interface
        wrapper, draft, cfg = original_load(c, kind, loss, anchors)
        assert isinstance(draft.fc, Interface) and draft.fc.kind == 'fivew'
        assert C.sha(C.ROOT / D.GD_INTERFACE) == D.GD_INTERFACE_SHA256
        src = torch.load(C.ROOT / D.GD_INTERFACE, weights_only=True, map_location='cpu')
        assert torch.equal(src['fusion'].float(), draft.fc.fusion.detach().float().cpu()), 'map source fusion != released fc'
        maps = src['maps'].float()
        assert tuple(maps.shape) == (5, 2560, 4096)
        assert F.apply_arm(draft, maps) == C.BODY_PARAMS
        assert torch.equal(draft.fc.W.detach().cpu(), maps) and not draft.fc.W.requires_grad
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
               'train.load_training -> original load_training + l6_fit.apply_arm(RelaySpec GD maps, frozen) + body LoRA r128']
    return train, argv, rebinds, dict(data=data_key, contract=contract, gd_files=gd_files)


def main():
    arm, preflight = parse()
    train, argv, rebinds, extra = setup(arm, preflight)
    C.provenance(f"l6d_fit{'_preflight' if preflight else ''}_{arm}",
                 extra=dict(extra, argv=argv, rebinds=rebinds, loop_sha256=C.sha(C.T1SWEEP / 'train.py'),
                            l6d_package=D.package_hashes()))
    sys.argv = argv
    train.main()
    if os.environ.get('LOCAL_RANK', '0') == '0':
        F.export_full(D.run_dir(arm, preflight) / 'export')
        print('L6D_EXPORT_DONE', D.run_dir(arm, preflight))


if __name__ == '__main__':
    main()
