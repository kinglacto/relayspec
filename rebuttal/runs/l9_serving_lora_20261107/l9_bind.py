#!/usr/bin/env python3
"""Build the resident serving banks for one bank set (CPU, 2 threads). Writes banks/<bankset>/ only.

  python l9_bind.py --plan                       (local, CPU: L1 selection.json -> validation/l1_binding.json)
  python l9_bind.py --bankset main [--o1]        (node08 CPU job: L1 subset-44 final fits at the selected LR)
  python l9_bind.py --bankset dry                (node08 CPU job: the paper's Sep-12 LoRA-target exports; dry run only)

Bank formats are the paper's (experiments/dflash_fivew_deployment_20260912/prepare_banks.py, the script that built the
Figure 4 bank): triple_bank.pt = {'architecture': 'five-W', 'domains': [math, kicad, nanocoder], 'weights': [3,2560,12800]}
holding each target's EXACT evaluated export fc.weight (batch_runtime.py prepends the native fc as group 0);
body_bank_r<r>.pt = {'domains', 'rank', 'alpha'=2r, 'layers': {i: {proj: {'A': [3,r,in], 'B': [3,out,r]}}}}.

main: for every (kind, target) the L1 run named in validation/l1_binding.json must have a completed summary whose contract
equals L1's audited final-fit release and a PASSED L1 export audit (fits_index/<run>.json, FP64 recomputation of
export = native (+) folded maps / native + 2 B A). The bank takes the maps from the export fc.weight (served exactly as
evaluated) and the LoRA factors from resume.pt['parameters'] (step 512). Independent checks here: maps reconstruction
F_i W_i vs export (relative error < 1e-4, the prepare_banks rule); for every LoRA projection the least-squares scale of
(export - native) on 2 B A is 1 +- 0.05 and the export's non-LoRA tensors equal the native drafter bit for bit.
dry: maps = paper export fc.weight; LoRA factors = rank-r truncated SVD of (export - native) per projection (the Sep-12
body_r128 factors were not preserved as factors); marked dry_run_only and never used for a reported number.
dry sources (README "Pending checks resolved", P-L9-5): the Sep-12 exports survive only as trained-tensor assets
(~/spec_decode/transformers_20260912_assets/<d>_maps_full.safetensors = fc.weight only, <d>_body_r128.safetensors = the 35
merged projection weights; the full export folders on node06 are gone). A dry_sources.json entry {'asset', 'asset_sha256'}
is composed as native with the asset's tensors substituted (dry_asset_export); an {'export_dir', 'export_sha256'} entry is
read as before. The paper's prepare_banks.py itself read fc.weight from these assets: the paper's Figure 4 triple_bank.pt
weights are byte-identical to the three maps_full assets' fc.weight.
Also writes per-target adapter files (targets/) for the swap/memory micro-benchmark and bind_receipt.json.
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_l9 as C  # noqa: E402

PROJ = [('self_attn', n) for n in ('q_proj', 'k_proj', 'v_proj', 'o_proj')] + [('mlp', n) for n in ('gate_proj', 'up_proj', 'down_proj')]


def l1_run(kind, domain, lr):
    return f'4b_{domain}_subset{C.L1_SUBSET}_{kind}_lr{lr}'


def plan(o1):
    sel = C.read(C.L1 / 'selection.json')['chosen']
    out = {}
    for arm, kind in C.L1_KIND.items():
        if arm == 'body_r16' and not o1:
            continue
        out[arm] = {}
        for d in C.DOMAINS:
            lr = sel[kind][d]
            if lr is None:
                raise SystemExit(f'L1 has no selected configuration for {kind}/{d}: L9 cannot bind this arm')
            run = l1_run(kind, d, lr)
            rel = C.L1 / 'validation' / f'{run}_release.json'
            if not rel.exists():
                raise SystemExit(f'L1 final-fit release missing: {rel}')
            out[arm][d] = dict(kind=kind, lr=lr, run=run, l1_release_contract=C.read(rel)['contract'])
    C.write(HERE / 'validation/l1_binding.json', dict(source='rebuttal/runs/l1_lora_sweep_20261107/selection.json',
                                                     selection_sha256=C.sha(C.L1 / 'selection.json'), arms=out))
    print('L1_BINDING_WRITTEN', {a: {d: v['run'] for d, v in x.items()} for a, x in out.items()})


def trained_keys(arm):
    """Tensor names an export changes: fc.weight for the maps arm, the 35 LoRA-merged projections for a body arm."""
    return {'fc.weight'} if arm == 'mapped' else {f'layers.{i}.{group}.{n}.weight' for i in range(5) for group, n in PROJ}


def dry_asset_export(arm, src, native):
    """Dry run only: the full export state = native with a trained-tensor asset's tensors substituted. The asset must
    have its pinned sha256 and hold exactly the arm's trained tensors with the native shapes/dtypes."""
    from safetensors.torch import load_file
    path = Path(src['asset'])
    assert C.sha(path) == src['asset_sha256'], (arm, str(path))
    part = load_file(str(path))
    assert set(part) == trained_keys(arm), (arm, sorted(set(part) ^ trained_keys(arm))[:4])
    for k, v in part.items():
        assert v.shape == native[k].shape and v.dtype == native[k].dtype, (arm, k, v.shape, v.dtype)
    export = dict(native)
    export.update(part)
    return export


def save(obj, path):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)
    return C.sha(path)


def maps_check(native, export, params):
    """prepare_banks.py rule: CPU reconstruction F_i W_i vs export relative error < 1e-4."""
    fusion = native['fc.weight'].float()
    weight = __import__('torch').cat([fusion[:, i * 2560:(i + 1) * 2560] @ params[f'fc.A.{i}'].float() for i in range(5)], 1).bfloat16()
    rel = float((weight.float() - export['fc.weight'].float()).norm() / export['fc.weight'].float().norm().clamp_min(1e-20))
    assert rel < 1e-4, ('maps reconstruction differs beyond FP32/BF16 rounding', rel)
    return rel


def body_factors_from_params(params, rank):
    out = {}
    for i in range(5):
        for group, n in PROJ:
            mod = f'layers.{i}.{group}.{n}'
            a, b = params[mod + '.lora_A.default.weight'], params[mod + '.lora_B.default.weight']
            assert a.shape[0] == b.shape[1] == rank, (mod, a.shape, b.shape)
            out[mod] = (a, b)
    assert len(out) == 35 and sum(len(v) for v in out.values()) == 70
    assert sum(a.numel() + b.numel() for a, b in out.values()) == rank * 286_720
    return out


def body_factors_svd(native, export, rank):
    import torch
    out = {}
    for i in range(5):
        for group, n in PROJ:
            mod = f'layers.{i}.{group}.{n}'
            delta = export[mod + '.weight'].float() - native[mod + '.weight'].float()
            u, s, v = torch.svd_lowrank(delta, q=rank + 16, niter=6)
            root = s[:rank].sqrt()
            out[mod] = ((root[:, None] * v[:, :rank].T).contiguous(), (u[:, :rank] * root[None, :] / C.LORA_SCALE).contiguous())
    return out


def body_check(native, export, factors):
    import torch
    report = {}
    for mod, (a, b) in factors.items():
        d_exp = export[mod + '.weight'].float() - native[mod + '.weight'].float()
        d_fac = C.LORA_SCALE * (b.float() @ a.float())
        scale = float((d_exp * d_fac).sum() / (d_fac * d_fac).sum().clamp_min(1e-30))
        resid = float((d_exp - d_fac).norm() / d_exp.norm().clamp_min(1e-30))
        report[mod] = dict(ls_scale=scale, relative_residual=resid)
        assert abs(scale - 1) < 0.05, (mod, scale)
    lora_keys = {m + '.weight' for m in factors}
    frozen = [k for k in native if k not in lora_keys and k != 'fc.weight']
    assert all(torch.equal(native[k], export[k]) for k in frozen), 'export changed a frozen tensor'
    return report, len(frozen)


def build(bankset, o1):
    import torch
    from safetensors.torch import load_file, save_file
    torch.set_num_threads(2)
    out = C.bankset_dir(bankset)
    native = load_file(str(C.ROOT / C.DRAFT / 'model.safetensors'))
    native_cfg = C.sha(C.ROOT / C.DRAFT / 'config.json')
    receipt = dict(bankset=bankset, dry_run_only=bankset == 'dry', started=time.time(), native_draft_sha256=C.sha(C.ROOT / C.DRAFT / 'model.safetensors'),
                   arms={}, files={})
    if bankset == 'main':
        binding = C.read(HERE / 'validation/l1_binding.json')['arms']
    else:
        binding = C.read(HERE / 'validation/dry_sources.json')['arms']
    arms = ['mapped', 'body'] + (['body_r16'] if o1 and bankset == 'main' else [])
    for arm in arms:
        rank = C.all_arms(True)[arm].get('rank')
        weights, factors, info = [], [], {}
        for d in C.DOMAINS:
            src = binding[arm][d]
            if bankset == 'main':
                folder = C.L1 / 'fits' / src['run']
                s = C.read(folder / 'summary.json')
                idx = C.read(C.L1 / 'fits_index' / f"{src['run']}.json")
                assert s['complete'] and not s['preflight'] and s['contract'] == src['l1_release_contract'] == idx['contract']
                assert idx['passed'] and idx['export_sha256'] == C.sha(folder / 'export/model.safetensors')
                export_dir = folder / 'export'
                state = torch.load(folder / 'resume.pt', weights_only=False, map_location='cpu', mmap=True)
                assert state['contract'] == s['contract'] and state['step'] == 512
                params = state['parameters']
            elif 'asset' in src:      # dry run from a Sep-12 trained-tensor asset (P-L9-5)
                export_dir, params = None, None
            else:
                export_dir = C.ROOT / src['export_dir']
                assert C.sha(export_dir / 'model.safetensors') == src['export_sha256'], (arm, d)
                params = None
            if export_dir is None:
                export = dry_asset_export(arm, src, native)
                row = dict(source=src, export_dir=None, export_sha256=None, asset_sha256=src['asset_sha256'])
            else:
                export = load_file(str(export_dir / 'model.safetensors'))
                assert export.keys() == native.keys() and C.sha(export_dir / 'config.json') == native_cfg
                rel_dir = export_dir.relative_to(C.ROOT) if C.ROOT in export_dir.parents else export_dir
                row = dict(source=src, export_dir=str(rel_dir), export_sha256=C.sha(export_dir / 'model.safetensors'))
            if arm == 'mapped':
                row['maps_reconstruction_relative_error'] = maps_check(native, export, params) if params is not None else None
                w = export['fc.weight']
                assert w.shape == (2560, 12800) and w.dtype == torch.bfloat16
                weights.append(w)
                row['target_file_sha256'] = {}
                tdir = out / 'targets'
                tdir.mkdir(parents=True, exist_ok=True)
                save_file({'fc.weight': w.contiguous()}, str(tdir / f'{d}_maps_merged.safetensors'))
                row['target_file_sha256']['merged'] = C.sha(tdir / f'{d}_maps_merged.safetensors')
                if params is not None:
                    save_file({f'fc.A.{i}': params[f'fc.A.{i}'].float().contiguous() for i in range(5)}, str(tdir / f'{d}_maps_unmerged_fp32.safetensors'))
                    row['target_file_sha256']['unmerged_fp32'] = C.sha(tdir / f'{d}_maps_unmerged_fp32.safetensors')
            else:
                fac = body_factors_from_params(params, rank) if params is not None else body_factors_svd(native, export, rank)
                row['factor_check'], row['frozen_tensors_exact'] = body_check(native, export, fac)
                row['factor_source'] = 'resume.pt parameters (step 512)' if params is not None else f'rank-{rank} SVD of export-native (dry run)'
                factors.append({m: (a.bfloat16().contiguous(), b.bfloat16().contiguous()) for m, (a, b) in fac.items()})
                tdir = out / 'targets'
                tdir.mkdir(parents=True, exist_ok=True)
                flat = {}
                for m, (a, b) in factors[-1].items():
                    flat[m + '.lora_A'] = a
                    flat[m + '.lora_B'] = b
                save_file(flat, str(tdir / f'{d}_body_r{rank}.safetensors'))
                row['target_file_sha256'] = {'factors_bf16': C.sha(tdir / f'{d}_body_r{rank}.safetensors')}
            info[d] = row
            del export
        if arm == 'mapped':
            receipt['files']['triple_bank.pt'] = save({'architecture': 'five-W', 'domains': C.DOMAINS, 'weights': torch.stack(weights)},
                                                      out / 'triple_bank.pt')
            # raw BF16 bytes of the stacked weights (torch.save archives differ in name/serialization id, so the file
            # sha256 cannot be compared): the paper's Figure 4 triple_bank.pt (job 33123..33139 runtime snapshots) has
            # storage sha256 a0de89ad36986b42ae0bda6653c056dd3120cd2062d939e1c1e8ceff781ab797 (README P-L9-7)
            receipt['triple_bank_weights_raw_sha256'] = __import__('hashlib').sha256(
                torch.stack(weights).contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        else:
            bank = {'domains': C.DOMAINS, 'rank': rank, 'alpha': 2 * rank, 'layers': {}}
            for i in range(5):
                bank['layers'][str(i)] = {}
                for group, n in PROJ:
                    m = f'layers.{i}.{group}.{n}'
                    bank['layers'][str(i)][n] = {'A': torch.stack([f[m][0] for f in factors]), 'B': torch.stack([f[m][1] for f in factors])}
            receipt['files'][f'body_bank_r{rank}.pt'] = save(bank, out / f'body_bank_r{rank}.pt')
        receipt['arms'][arm] = info
    receipt['targets'] = {p.name: C.sha(p) for p in sorted((out / 'targets').glob('*.safetensors'))}
    receipt['seconds'] = time.time() - receipt.pop('started')
    receipt['wrapper_sha256'] = C.sha(__file__)
    C.write(out / 'bind_receipt.json', receipt)
    print('BIND_DONE', bankset, receipt['files'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--bankset', choices=['main', 'dry'])
    ap.add_argument('--o1', action='store_true')
    a = ap.parse_args()
    if a.plan:
        plan(a.o1)
        return
    C.guard('bind_authorized')
    if a.o1:
        C.guard('o1_body_r16_authorized')
    build(a.bankset, a.o1)


if __name__ == '__main__':
    main()
