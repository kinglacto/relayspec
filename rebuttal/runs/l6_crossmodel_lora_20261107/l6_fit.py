#!/usr/bin/env python3
"""L6 fit wrapper: drafter-body LoRA r128 behind a FROZEN projection, trained with the paper's T1 output objective (AUF)
by the paper's own Table 22 loop experiments/dflash_phase2_20260913/t1_sweep/train.py (unchanged, from its original path).

  python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/l6_crossmodel_lora_20261107/l6_fit.py \
      --arm {xavier_r128_lr1e-4,lsq_r128_lr1e-4,xavier_r128_lr1e-3,lsq_r128_lr1e-3} [--preflight]

Why AUF and not the reconstruction objective: Eq. 5 (interfaces.Reconstruction) compares the mapped features W_i h_t and
the normalized fused context RMSNorm(F W h_t) with the source features; it never runs the drafter body. With the projection
frozen, a body LoRA has identically zero gradient under Eq. 5 (test_cpu.py T5 proves this on the paper's class). The
paper's output-level objective for T1 is the Table 22 AUF recipe (this loop): 8,192 trajectories, 32 anchors, 3 epochs =
3,072 updates, global batch 8, AdamW wd 0, clip 1, 5% warmup + cosine, seed 42 (init/shuffle/anchors), final checkpoint.

The loop is the paper's file; this wrapper rebinds module-level names only (the t1_objectives fit_phase2.py pattern):
  train.R             -> this package (runs/<cell>/ or validation_fits/<cell>/)
  train.read          -> original read(); <pkg>/setup/manifest.json is redirected to the ORIGINAL phase2 setup/manifest.json
                         and its AUF template (T1_fivew_auf_n4096_a32) gains a 'rebuttal' block naming the L6 arm (recorded
                         in the cell, summary and resume contract). Every recipe value comes from the template + the loop's
                         own CLI (--examples 8192 --epochs 3 --anchors 32 --lr <arm LR> --loss auf).
  train.release       -> this package's gate (policy + validation/fit_<arm>_release.json, contract common_l6.arm_contract)
  train.load_training -> the ORIGINAL assets.load_training(c, 'fivew', 'auf', 32) (source Qwen3-4B DFlash drafter, Interface
                         'fivew' with the paper's seed-42 Xavier maps, source embedding/head, Online wrapper, pinned AUF),
                         then ONLY: (lsq) copy the closed-form maps into Interface.W; freeze Interface.W; inject the paper's
                         body LoRA (assets.body_only / auf32 build('body_r128') config: r 128, alpha 256, dropout 0, bias
                         none, q/k/v/o/gate/up/down, all 5 layers); cast trainable (LoRA) parameters to FP32 (= auf32 build).
--mse-cache (the loop's own Cache root) points at the t1_objectives S2 dense cache (read-only).
After the loop returns, rank 0 writes runs/<cell>/export/model.safetensors: the released Qwen3-4B DFlash drafter file with
the 35 LoRA-merged body weights (auf32 model.export formula: base.float() + get_delta_weight().float() -> BF16) and the
folded projection fc.weight (= the loop's own export/overrides.safetensors, which the loop still writes unchanged).
That file is what the canonical evaluator loads (pair T1: fc rebuilt at 20,480 inputs; load_state_dict strict=False,
no unexpected keys). l6_export_audit.py checks it independently in FP64 on CPU.
"""
import copy
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402

HANDLE = {}


def parse():
    argv = sys.argv[1:]
    if '--arm' not in argv:
        raise SystemExit('usage: l6_fit.py --arm <arm> [--preflight]')
    arm = argv[argv.index('--arm') + 1]
    extra = [a for a in argv if a not in ('--arm', arm, '--preflight')]
    if extra or arm not in C.ARMS:
        raise SystemExit(f'unknown arm {arm} or unexpected arguments {extra}')
    return arm, '--preflight' in argv


def lsq_binding(preflight):
    """Closed-form maps for the lsq arms: path + sha256 of the solver's interface.pt and its contract (l6_solve.py)."""
    d = C.solve_dir(preflight)
    s = C.read(d / 'summary.json')
    if not (s['complete'] and s['preflight'] == preflight):
        raise RuntimeError(f'least-squares solve incomplete: {d}')
    return dict(path=str((d / 'interface.pt').relative_to(C.ROOT)), interface_sha256=C.sha(d / 'interface.pt'),
                solve_contract=s['contract'], export_sha256=C.sha(d / 'export/overrides.safetensors'), preflight=preflight)


def apply_arm(draft, lsq_maps=None):
    """The only model change of an L6 arm, applied to the paper-built drafter (draft.fc = Interface 'fivew' at the paper's
    seed-42 Xavier init): (lsq) copy the closed-form maps into W; freeze W; inject the paper's body LoRA config; cast the
    trainable (LoRA) parameters to FP32 exactly as dflash_auf32_20260912/model.py build() does. Returns the trainable count."""
    import torch
    from peft import LoraConfig, inject_adapter_in_model
    iface = draft.fc
    assert torch.equal(iface.W.detach(), iface.initial), 'paper init expected before any change'
    if lsq_maps is not None:
        assert tuple(lsq_maps.shape) == tuple(iface.W.shape) and bool(torch.isfinite(lsq_maps).all())
        with torch.no_grad():
            iface.W.copy_(lsq_maps.to(device=iface.W.device, dtype=iface.W.dtype))
    iface.W.requires_grad_(False)
    inject_adapter_in_model(LoraConfig(**C.LORA), draft)
    for p in draft.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable = [(n, p) for n, p in draft.named_parameters() if p.requires_grad]
    assert trainable and all('.lora_' in n and p.dtype == torch.float32 for n, p in trainable)
    assert not any(p.requires_grad for p in iface.parameters())
    return sum(p.numel() for _, p in trainable)


def rebuttal_block(arm, lsq):
    a = C.ARMS[arm]
    return dict(package=C.REL, arm=arm, study='L6', interface=a['interface'], interface_trainable=False,
                interface_init='paper Xavier-uniform maps, seed 42 (interfaces.initial_maps)' if a['interface'] == 'xavier'
                else 'closed-form weighted least squares (dflash_matched_domain_closed_form_20260924/regression.py)',
                lsq=lsq, body_lora=dict(C.LORA), body_lora_dtype='float32', objective='AUF (pinned auf32 objectives.py)')


def setup(arm, preflight):
    a = C.ARMS[arm]
    C.verify_pins('fit')
    C.guard('fit_preflight_authorized' if preflight else 'fit_authorized', C.arm_optional(arm))
    data_key = C.t1o_data_contract()
    lsq = lsq_binding(preflight) if a['interface'] == 'lsq' else None
    if not preflight:
        C.require_release(f'fit_{arm}_release.json', C.arm_contract(arm, data_key, C.digest(lsq) if lsq else None))
    train = C.load_original(C.T1SWEEP / 'train.py', 'l6_t1sweep_train')
    original_read, original_load = train.read, train.load_training

    def patched_read(path):
        path = Path(path)
        if path == PKG / 'setup/manifest.json':
            value = copy.deepcopy(original_read(C.OLD / 'setup/manifest.json'))
            template = next(f for f in value['fits'] if f['id'] == a['template'])
            template['rebuttal'] = rebuttal_block(arm, lsq)
            return value
        return original_read(path)

    def release(c, stage):
        if stage != 'train' or c.get('pair') != 'T1' or C.p2digest(c) != C.CONFIG_REVISION:
            raise RuntimeError(f'unexpected release request {stage} for {c.get("pair")}')
        if not preflight:
            C.require_release(f'fit_{arm}_release.json', C.arm_contract(arm, data_key, C.digest(lsq) if lsq else None))

    def load_training(c, kind, loss, anchors):
        if (kind, loss, anchors) != ('fivew', 'auf', C.ANCHORS):
            raise RuntimeError('L6 expects the five-map AUF template')
        import torch
        from interfaces import Interface
        wrapper, draft, cfg = original_load(c, kind, loss, anchors)
        assert isinstance(draft.fc, Interface) and draft.fc.kind == 'fivew'
        maps = torch.load(C.ROOT / lsq['path'], weights_only=True, map_location='cpu')['maps'] if lsq else None
        assert apply_arm(draft, maps) == C.BODY_PARAMS
        HANDLE.update(draft=draft, iface=draft.fc, cfg=cfg, config=c)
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
    rebinds = ['train.R -> package', 'train.read -> original read + template rebuttal block', 'train.release -> package gate',
               'train.load_training -> original load_training + frozen projection + body LoRA r128']
    return train, argv, rebinds, dict(data=data_key, lsq=lsq)


def export_full(out):
    """Full drafter export of the trained arm (rank 0): released drafter tensors, 35 LoRA-merged body weights, folded fc."""
    import torch
    from peft.tuners.lora.layer import LoraLayer
    from safetensors.torch import load_file, save_file
    draft, iface, c = HANDLE['draft'], HANDLE['iface'], HANDLE['config']
    base_file = C.ROOT / c['source_draft'] / 'model.safetensors'
    state = load_file(str(base_file))
    merged = {}
    for name, mod in draft.named_modules():
        if isinstance(mod, LoraLayer):
            key = name + '.weight'
            assert key in state and state[key].shape == mod.base_layer.weight.shape, key
            merged[key] = (mod.base_layer.weight.float() + mod.get_delta_weight('default').float()).to(
                dtype=torch.bfloat16, device='cpu').contiguous()
    assert len(merged) == 35, len(merged)
    state.update(merged)
    loop_override = load_file(str(out / 'overrides.safetensors'))['fc.weight']   # the loop's own folded projection
    recomputed = iface.folded().detach().to(dtype=torch.bfloat16, device='cpu').contiguous()
    assert loop_override.shape == (2560, 5 * 4096) and loop_override.dtype == torch.bfloat16
    state['fc.weight'] = loop_override
    save_file(state, str(out / 'model.safetensors'))
    C.write(out / 'l6_export.json', dict(base_draft=c['source_draft'], base_sha256=C.sha(base_file), merged=sorted(merged),
                                         fc_source='export/overrides.safetensors (written by the unchanged loop)',
                                         fc_recomputed_bit_identical=bool(torch.equal(recomputed, loop_override)),
                                         formula='auf32 model.export: base.float()+get_delta_weight().float() -> bf16',
                                         sha256=C.sha(out / 'model.safetensors')))


def main():
    arm, preflight = parse()
    train, argv, rebinds, extra = setup(arm, preflight)
    C.provenance(f"fit{'_preflight' if preflight else ''}_{arm}", extra=dict(extra, argv=argv, rebinds=rebinds,
                 loop_sha256=C.sha(C.T1SWEEP / 'train.py')))
    sys.argv = argv
    train.main()
    import os
    if os.environ.get('LOCAL_RANK', '0') == '0':
        export_full(C.run_dir(arm, preflight) / 'export')
        print('L6_EXPORT_DONE', C.run_dir(arm, preflight))


if __name__ == '__main__':
    main()
