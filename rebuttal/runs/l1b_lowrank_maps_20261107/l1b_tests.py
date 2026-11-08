#!/usr/bin/env python3
"""CPU-only checks of the package (no CUDA, no Turing access, no job submission). Writes audit/cpu_tests.json.

  python3 -B l1b_tests.py --tmp <scratch directory outside the repository>   (temporary files are deleted at the end)

T1 pins and static contract diffs: every reused L1/L45 file has its pinned SHA-256; L1's pinned paper sources verify;
   l1b_verify.static() (V1 L1 transform, V2 L45 transform, V3 pca.py transform, V4 auf32 == five_ba32 on the maps path).
T2 fit wrapper, stage 1 and stage 2: the module is compiled by L1's / L45's own code; L1b rebinds only HERE,
   execution_guard, source_hashes, load_model and KINDS; identity names; the guard refuses while the policy is false;
   no fit can start before the widened PCA is audited. IDENTITY (CPU): with kind maps_full the L1b implementation map
   minus the l1b/* entries equals L1's audited map, and the resulting contract digest equals L1's released maps_full
   contract for every target x LR (12/12); the stage-2 map minus l1b/* equals L45's audited map.
T3 MapsDelta at the real sizes: A_i equals PEFT 0.20's lora_A bit for bit from the same RNG state (r = 180), B = 0,
   scaling 2 = PEFT's; parameter counts 25,600 r; STEP-0 IDENTITY: merged() == F exactly and its BF16 cast == the
   unadapted fc weight; forward == the paper's identity-initialized MapProjection forward bit for bit (BF16 autocast
   and FP32); trained-state forward == x @ merged()^T; the paper's UNCHANGED export() writes fc.weight = F at step 0;
   export of existing kinds (maps_full, maps_r128, fusion_delta) is byte-identical before and after install_build.
T4 the paper's real build() (dflash_auf32_20260912/model.py) on the meta device with stubbed file I/O, through
   install_build: mapsdelta_r180/768 give a MapsDelta fc (subclass of the paper's MapProjection) with 25,600 r trainable
   parameters and everything else frozen, AUF configured; maps_full through the wrapped build gives the paper's
   MapProjection (32,768,000); the module's MapProjection/export globals are restored/unchanged afterwards.
T5 widened PCA + factorized maps: pca.py transformation lines; top-768 slice keeps the top-128 columns; the paper's
   MapProjection(weight, r) with a widened basis file gives A = Q[:, :r]^T, B = Q[:, :r], 25,600 r parameters.
T6 export audit rule: gamma_{2561+r} / gamma_{2560+r} - 1 < 1/(2560+r) (the strictly rigorous mapsdelta bound differs from
   the pre-registered gamma_{2560+r} by one unit roundoff on S, recorded by the audit); on synthetic real-size trained-like
   parameters an FP32 merged() export passes L1's A2 rule for mapsdelta and maps_r, while a
   TF32-style composition and a 3-ulp corruption of 2 % of the elements fail; for mapsdelta (I + small correction, tight
   bound) a 3-ulp corruption of 0.5 % fails too. For factorized maps the worst-case bound is loose (|B||A| >> |BA|), as
   for L1's maps_r128, so small sparse corruptions are caught by the 1 % mismatch limit only (reported as info).
T7 evaluation wrapper: L1's l1_eval loaded unchanged; test case = canonical case; dev case = L1's dev case; code map =
   L1's audited template code map + l1b/l1b_eval.py exactly (so the contract equals the prediction); the guard refuses;
   checkpoint patterns.
T8 job rendering: every renderable stage renders; <= 4 GPUs per plan; CPU-only jobs <= 2 CPUs/16G; node08, account,
   partition, qos; time limits as pre-registered; node check under the lock; no sbatch/scancel/srun call in any file;
   total estimate <= 40 GPU-h.
T9 selection rule (L1's choose) and the stage-2 reach/frontier tables on synthetic curves.
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1b import (ROOT, L1, L45, X, DOMAINS, LRS, S1_KINDS, DELTA_KINDS, DELTA_RANKS, PCA_RANKS, PCA_TOPK, PER_RANK,  # noqa: E402
                        KIND_PARAMS, L1_MANIFEST, digest, read, sha, write, verify_pins, load_l1)

RESULTS = []
TMP = None
AUF32 = ROOT / 'experiments/dflash_auf32_20260912'


TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def run(fn):
    try:
        info = fn(); RESULTS.append(dict(test=fn.__name__, passed=True, info=info)); print('PASS', fn.__name__, info if info else '', flush=True)
    except Exception:  # noqa: BLE001
        RESULTS.append(dict(test=fn.__name__, passed=False, error=traceback.format_exc())); print('FAIL', fn.__name__); traceback.print_exc()


_MODEL = []


def auf32_model():
    """The historical auf32 model module, imported as fit_lora.load_model imports it (local laptop: PEFT's optional
    torchao dispatcher is declared unavailable, as in L1's test_cpu.py T3; it does not change how nn.Linear is wrapped)."""
    if _MODEL:
        return _MODEL[0]
    import peft.import_utils
    import peft.tuners.lora.torchao as peft_torchao
    peft.import_utils.is_torchao_available = peft_torchao.is_torchao_available = lambda: False
    os.environ.update(SD_DOMAIN='math', SD_OBJECTIVE='auf', SD_ANCHORS='32')
    for k in ('common', 'model', 'objectives'):
        sys.modules.pop(k, None)
    sys.path.insert(0, str(AUF32))
    import model
    assert Path(model.__file__).resolve() == (AUF32 / 'model.py').resolve()
    _MODEL.append(model)
    return model


@test
def t1_pins_and_static():
    verify_pins()
    n = len(load_l1('pinned', 'l1_pinned').verify())
    import l1b_verify
    assert l1b_verify.static()
    return dict(l1_pinned_paper_sources=n)


@test
def t2_fit_wrapper_and_contract_identity():
    import l1b_fit
    os.environ.pop('SLURM_JOB_ID', None)
    l1_fit = l1b_fit.l1_modules()
    l1_audit = load_l1('audit_fits', 'l1_audit_fits')
    placeholder = {f'l1b/pca/{d}_pca.pt': '0' * 64 for d in DOMAINS}
    l1_fit.pca_hashes = lambda: dict(read(L1 / 'validation/pca_sha256.json'))      # node files; recorded values
    l1b_fit.l1b_pca_hashes = lambda: dict(placeholder)                               # written at gate G1
    out = {}
    # ---- stage 1
    mod = l1_fit.build_module(3e-4)
    l1_fit.install(mod, 3e-4, 43)
    before = {k: getattr(mod, k) for k in ('identity', 'main', 'batches', 'LR')}
    l1b_fit.install(mod, l1_fit, 1, 43)
    assert mod.HERE == PKG and mod.LR == 3e-4 and all(k in mod.KINDS for k in S1_KINDS) and mod.__file__ == str(X / 'fit_lora.py')
    assert all(getattr(mod, k) is v for k, v in before.items()), 'L1b must not rebind identity/main/batches/LR'
    assert mod.identity('math', 43, 'mapsdelta_r180') == 'math_subset43_mapsdelta_r180_lr3e-4'
    for pf in (True, False):
        try:
            mod.execution_guard(preflight=pf); raise AssertionError('guard did not refuse')
        except RuntimeError as e:
            assert 'execution_policy.json' in str(e)
    impl = mod.source_hashes()
    l1b_keys = sorted(k for k in impl if k.startswith('l1b/'))
    assert l1b_keys == sorted(['l1b/l1b_fit.py', 'l1b/common_l1b.py', 'l1b/l1b_mapsdelta.py'] + list(placeholder))
    stripped = {k: v for k, v in impl.items() if not k.startswith('l1b/')}
    assert stripped == l1_audit.implementation(), 'L1b map minus l1b/* != L1 audited implementation map'
    hits = 0
    for d in DOMAINS:
        for lr in LRS:
            c = dict(manifest=L1_MANIFEST[(d, 43)], kind='maps_full', size='4b', pins=l1_audit.paper_pins('maps_full'),
                     implementation=stripped, lr=LRS[lr], epochs=1, batch=8, anchors=32)
            hits += digest(c) == read(L1 / 'validation' / f'4b_{d}_subset43_maps_full_lr{lr}_release.json')['contract']
    assert hits == 12, hits
    out['stage1_maps_full_contracts_equal_L1_releases'] = hits
    # without the audited widened PCA no fit can start
    import common_l1b
    if not (PKG / 'validation/pca_sha256.json').exists():
        try:
            common_l1b.l1b_pca_hashes(); raise AssertionError('PCA record not required')
        except SystemExit:
            pass
    # ---- stage 2
    l4, l1_fit2 = l1b_fit.l45_modules()
    assert l1_fit2 is l1_fit or Path(l1_fit2.__file__).resolve() == Path(l1_fit.__file__).resolve()
    l1_fit2.pca_hashes = l1_fit.pca_hashes
    mod2 = l4.build_module(l1_fit2, 1e-3, 512)
    l4.install(l1_fit2, mod2, 1e-3, 512)
    l1b_fit.install(mod2, l1_fit2, 2, 43)
    assert (mod2.STEPS, mod2.EXAMPLES, mod2.LR, mod2.HERE) == (64, 512, 1e-3, PKG)
    assert mod2.identity('kicad', 43, 'body_r16') == 'kicad_subset43_body_r16_lr1e-3_n512'
    try:
        mod2.execution_guard(preflight=False); raise AssertionError('guard did not refuse')
    except RuntimeError as e:
        assert 's2_fit_authorized' in str(e)
    l45_audit = load_l1('audit_fits', 'l1_audit_fits') and __import__('common_l1b').load_l45('audit_fits', 'l45_audit_fits')
    impl2 = {k: v for k, v in mod2.source_hashes().items() if not k.startswith('l1b/')}
    assert impl2 == l45_audit.implementation(), 'stage-2 map minus l1b/* != L45 audited implementation map'
    out['stage2_map_equals_L45'] = True
    return out


@test
def t3_mapsdelta_numerics_peft_export():
    import torch
    from torch import nn
    from safetensors.torch import load_file
    import l1b_mapsdelta
    from peft import LoraConfig, inject_adapter_in_model
    model = auf32_model()
    cls = l1b_mapsdelta.make_class(model.MapProjection)
    assert issubclass(cls, model.MapProjection)
    info = {}
    # (a) PEFT equivalence of the init, r = 180
    r = 180

    class Five(nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(5):
                setattr(self, f'l{i}', nn.Linear(2560, 2560, bias=False, dtype=torch.bfloat16))
    dummy = Five()
    torch.manual_seed(7)
    inject_adapter_in_model(LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0, bias='none', target_modules=[f'l{i}' for i in range(5)]), dummy)
    peft_a = [getattr(dummy, f'l{i}').lora_A['default'].weight.detach().float() for i in range(5)]
    peft_b = [getattr(dummy, f'l{i}').lora_B['default'].weight.detach().float() for i in range(5)]
    assert all(getattr(dummy, f'l{i}').scaling['default'] == 2.0 for i in range(5))
    assert peft_a[0].dtype == torch.float32 and getattr(dummy, 'l0').lora_A['default'].weight.dtype == torch.bfloat16
    del dummy
    g = torch.Generator().manual_seed(1)
    weight = (torch.randn(2560, 12800, generator=g) * 0.02).to(torch.bfloat16)
    torch.manual_seed(7)
    md = cls(weight, r)
    assert all(torch.equal(md.A[i].detach(), peft_a[i]) for i in range(5)), 'A init differs from PEFT lora_A'
    assert all(torch.equal(md.B[i].detach(), peft_b[i]) and not md.B[i].abs().max() for i in range(5))
    assert md.scaling == 2.0 and md.lora_alpha == 2 * r
    info['peft_identical_init_r180'] = True
    bound = 1 / math.sqrt(2560)   # kaiming_uniform(a=sqrt(5)) on fan_in 2560; BF16 rounding may add <= 2^-8 relative
    assert float(md.A[0].detach().abs().max()) <= bound * (1 + 2 ** -8)
    # (b) parameter counts
    for rr in DELTA_RANKS:
        with torch.device('meta'):
            m2 = cls(torch.empty(2560, 12800, dtype=torch.bfloat16), rr)
        n = sum(p.numel() for p in m2.parameters() if p.requires_grad)
        assert n == PER_RANK * rr == KIND_PARAMS[f'mapsdelta_r{rr}'], (rr, n)
    # (c) step 0: merged == F exactly
    mg = md.merged()
    assert torch.equal(mg, weight.float()) and torch.equal(mg.to(torch.bfloat16), weight)
    # (d) step-0 forward == the paper's identity maps forward, bit for bit
    paper = model.MapProjection(weight, 0, False)
    x = (torch.randn(2, 6, 12800, generator=g)).to(torch.bfloat16)
    with torch.no_grad():
        with torch.autocast('cpu', dtype=torch.bfloat16):
            y_md, y_paper = md(x), paper(x)
        assert y_md.dtype == y_paper.dtype == torch.bfloat16 and torch.equal(y_md, y_paper)
        y32_md, y32_paper = md.float()(x.float()), paper.float()(x.float())
        assert torch.equal(y32_md, y32_paper)
        plain = torch.nn.functional.linear(x.float(), weight.float())
        info['step0_fp32_vs_single_gemm_max_abs'] = float((y32_md - plain).abs().max())
    md = cls(weight, r)                       # back to BF16 base
    paper = model.MapProjection(weight, 0, False)
    # (e) trained state: forward consistent with merged()
    with torch.no_grad():
        for i in range(5):
            md.B[i].copy_(torch.randn(2560, r, generator=g) * 0.01)
        f32 = cls(weight, r).float()
        f32.load_state_dict(md.state_dict()); f32.base = weight.float()
        xf = x.float()
        assert torch.allclose(f32(xf), xf @ f32.merged().T, rtol=1e-4, atol=1e-4)
    # (f) the paper's unchanged export(): step 0 writes fc.weight == F; trained writes merged()

    class Fake(nn.Module):
        def __init__(self, fc):
            super().__init__(); self.fc = fc; self.norm = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    out = TMP / 'export'
    step0 = cls(weight, r)
    fake = Fake(step0); fake.norm.weight.requires_grad_(False)
    model.export(SimpleNamespace(draft_model=fake), None, 'mapsdelta_r180', out / 'step0')
    e0 = load_file(str(out / 'step0/model.safetensors'))
    assert set(e0) == {'fc.weight', 'norm.weight'} and torch.equal(e0['fc.weight'], weight)
    model.export(SimpleNamespace(draft_model=Fake(md)), None, 'mapsdelta_r180', out / 'trained')
    e1 = load_file(str(out / 'trained/model.safetensors'))
    assert torch.equal(e1['fc.weight'], md.merged().detach().to(torch.bfloat16))
    # (g) export of existing kinds is byte-identical before/after install_build (export and globals untouched)
    export_before, cls_before = model.export, model.MapProjection

    def export_bytes(tag):
        torch.manual_seed(3)
        mods = {'maps_full': model.MapProjection(weight, 0, False), 'maps_r128': model.MapProjection(weight, 128, True),
                'fusion_delta': model.FullDelta(weight)}
        with torch.no_grad():
            mods['fusion_delta'].delta.add_(0.001)
            mods['maps_full'].A[0].mul_(1.01)
        hashes = {}
        for k, m in mods.items():
            model.export(SimpleNamespace(draft_model=Fake(m)), None, k, out / f'{tag}_{k}')
            hashes[k] = sha(out / f'{tag}_{k}/model.safetensors')
        return hashes
    h0 = export_bytes('before')
    stub_calls = []
    original_build = model.build
    model.build = lambda k: (stub_calls.append((k, model.MapProjection)), model.MapProjection(weight, 0, False))[1]
    try:
        l1b_mapsdelta.install_build(model)
        built = model.build('mapsdelta_r180')
        assert isinstance(built, model._l1b_mapsdelta) and stub_calls[-1][0] == 'maps_full' and stub_calls[-1][1] is not cls_before
        model.build('maps_full'); assert stub_calls[-1] == ('maps_full', cls_before)
        assert model.MapProjection is cls_before and model.export is export_before
        h1 = export_bytes('after')
    finally:
        model.build = original_build; model._l1b_mapsdelta = None
    assert h0 == h1, (h0, h1)
    info['existing_kinds_export_unchanged'] = sorted(h0)
    shutil.rmtree(out)
    return info


@test
def t4_real_build_on_meta():
    import torch
    import l1b_mapsdelta
    model = auf32_model()
    DFlash, _, _ = model.load_upstream()
    from transformers import Qwen3Config
    cfg = Qwen3Config.from_pretrained(model.PAIR / 'draft'); cfg._attn_implementation = 'sdpa'
    with torch.device('meta'):
        shapes = {k: (v.shape, v.dtype) for k, v in DFlash(cfg).to(dtype=torch.bfloat16).state_dict().items()}

    class FakeSafe:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_tensor(self, name):
            return torch.empty(151936, 2560, dtype=torch.bfloat16, device='meta')
    saved = dict(load_file=model.load_file, safe_open=model.safe_open, cuda=torch.nn.Module.cuda, build=model.build,
                 cls=model.MapProjection, export=model.export)
    model.load_file = lambda p: {k: torch.empty(s, dtype=dt, device='meta') for k, (s, dt) in shapes.items()}
    model.safe_open = FakeSafe
    torch.nn.Module.cuda = lambda self, *a, **k: self
    info = {}
    try:
        l1b_mapsdelta.install_build(model)
        for kind in ['mapsdelta_r180', 'mapsdelta_r768', 'maps_full']:
            with torch.device('meta'):
                wrapper, _ = model.build(kind)
            draft = wrapper.draft_model
            trainable = sum(p.numel() for p in draft.parameters() if p.requires_grad)
            fc_params = sum(p.numel() for p in draft.fc.parameters())
            assert trainable == fc_params == KIND_PARAMS[kind], (kind, trainable)
            assert wrapper.loss_decay_gamma is None
            if kind == 'maps_full':
                assert type(draft.fc) is saved['cls']
            else:
                assert type(draft.fc) is model._l1b_mapsdelta and isinstance(draft.fc, saved['cls']) and draft.fc.rank == int(kind.rsplit('_r', 1)[1])
            assert model.MapProjection is saved['cls'] and model.export is saved['export']
            info[kind] = trainable
    finally:
        model.load_file, model.safe_open, model.build = saved['load_file'], saved['safe_open'], saved['build']
        torch.nn.Module.cuda = saved['cuda']; model.MapProjection = saved['cls']; model._l1b_mapsdelta = None
    return info


@test
def t5_widened_pca_and_factorized_maps():
    import torch
    import l1b_pca
    o, t = l1b_pca.transformed_tree()
    assert l1b_pca.TOPK_LINES == [11, 11] and PCA_TOPK == 768 >= max(PCA_RANKS)
    sym = torch.randn(3, 64, 64, dtype=torch.float64); sym = sym @ sym.transpose(1, 2)
    _, Q = torch.linalg.eigh(sym)
    assert torch.equal(Q[:, :, -48:].flip(-1)[:, :, :16], Q[:, :, -16:].flip(-1))
    model = auf32_model()
    root = TMP / 'pca_root'; (root / 'setup').mkdir(parents=True, exist_ok=True)
    q = torch.linalg.qr(torch.randn(5, 2560, PCA_TOPK, dtype=torch.float64))[0].float()
    torch.save({'basis': q, 'eigenvalues': torch.rand(5, 2560, dtype=torch.float64)}, root / 'setup/math_pca.pt')
    saved_r = model.R
    model.R = root
    try:
        weight = (torch.randn(2560, 12800) * 0.02).to(torch.bfloat16)
        info = {}
        for r in PCA_RANKS:
            m = model.MapProjection(weight, r, False)
            assert all(torch.equal(m.A[i].detach(), q[i][:, :r].T) and torch.equal(m.B[i].detach(), q[i][:, :r]) for i in range(5))
            n = sum(p.numel() for p in m.parameters())
            assert n == PER_RANK * r == KIND_PARAMS[f'maps_r{r}']
            info[f'maps_r{r}'] = n
    finally:
        model.R = saved_r
    shutil.rmtree(root)
    return info


@test
def t6_export_audit_rule():
    import torch
    rule = load_l1('export_index', 'l1_export_index')
    import l1b_export_index as ex
    for r in DELTA_RANKS + PCA_RANKS:
        assert rule.gamma(2561 + r) / rule.gamma(2560 + r) - 1 < 1 / (2560 + r) + 1e-6
    g = torch.Generator().manual_seed(5)
    base = {'fc.weight': (torch.randn(2560, 12800, generator=g) * 0.02).to(torch.bfloat16)}
    info = {}
    for kind, r in (('mapsdelta_r180', 180), ('maps_r384', 384)):
        params = {}
        for i in range(5):
            if kind.startswith('mapsdelta'):   # trained-like: PEFT-scale A, small B
                params[f'fc.A.{i}'] = (torch.rand(r, 2560, generator=g) * 2 - 1) / math.sqrt(2560)
                params[f'fc.B.{i}'] = torch.randn(2560, r, generator=g) * 1e-3
            else:                              # trained-like: PCA init Q Q^T plus a small update
                q = torch.linalg.qr(torch.randn(2560, r, generator=g))[0]
                params[f'fc.A.{i}'] = q.T + torch.randn(r, 2560, generator=g) * 1e-3
                params[f'fc.B.{i}'] = q + torch.randn(2560, r, generator=g) * 1e-3
        f = base['fc.weight'].float()

        def merged(rnd=lambda t: t):
            out = []
            for i, fi in enumerate(f.chunk(5, 1)):
                ba = rnd(params[f'fc.B.{i}']) @ rnd(params[f'fc.A.{i}'])
                m = (torch.eye(2560) + ba * 2.0) if kind.startswith('mapsdelta') else ba
                out.append(rnd(fi) @ rnd(m))
            return torch.cat(out, 1).to(torch.bfloat16)

        def tf32(t):
            return (t.contiguous().view(torch.int32) & ~((1 << 13) - 1)).view(torch.float32)

        def corrupt(t, frac):
            c = t.clone().view(-1)
            idx = torch.randperm(c.numel(), generator=g)[:int(c.numel() * frac)]
            c[idx] = (c[idx].view(torch.int16) + 3).view(torch.bfloat16)
            return c.view(2560, 12800)
        x64, bound = ex.fc_check(kind, base, {k: v.double() for k, v in params.items()}, rule)
        good = merged()
        ok, chk = rule.compare(good, x64, bound)
        bad_tf32, _ = rule.compare(merged(tf32), x64, bound)
        bad_half, chk_half = rule.compare(corrupt(good, 0.005), x64, bound)
        bad_two, _ = rule.compare(corrupt(good, 0.02), x64, bound)
        assert ok and not bad_tf32 and not bad_two, (kind, ok, bad_tf32, bad_two, chk)
        if kind.startswith('mapsdelta'):       # also within the strictly rigorous bound gamma_{2561+r}
            assert rule.compare(good, x64, bound * (rule.gamma(2561 + r) / rule.gamma(2560 + r)))[0]
        if kind.startswith('mapsdelta'):       # I + small correction: the bound is tight -> per-element rejection
            assert not bad_half, (kind, chk_half)
        info[kind] = dict(fp32_passes=ok, worst_err_over_tol=round(chk['max_err_over_tol'], 4), mismatch_fraction=chk['mismatch_fraction'],
                          tf32_rejected=not bad_tf32, corruption_2pct_rejected=not bad_two, corruption_0p5pct_rejected=not bad_half)
    return info


@test
def t7_eval_wrapper():
    import l1b_eval
    for k in ('common', 'evaluate'):
        sys.modules.pop(k, None)
    os.environ.pop('SLURM_JOB_ID', None)
    l1_eval = l1b_eval.load()
    canonical = l1b_eval.install(l1_eval, 'test', 'eval_test_authorized')
    assert canonical.HERE == PKG
    a = SimpleNamespace(pair=None, size='4b', domain='kicad', task=None, method='mapped', temperature=0.)
    test_case = canonical.resolve_case(a)
    assert test_case == l1_eval._canonical_case(a)
    tpl = read(L1 / 'validation/eval_templates.json')
    code = canonical.source_hashes()
    assert code == dict(tpl['kicad/test/mapped']['code'], **{'l1b/l1b_eval.py': sha(PKG / 'l1b_eval.py')}), 'code map != L1 template + l1b entry'
    l1b_eval.install(l1_eval, 'dev', 'eval_dev_authorized')
    dev_case = canonical.resolve_case(a)
    assert dev_case == tpl['kicad/dev/mapped']['case'] and test_case == tpl['kicad/test/mapped']['case']
    try:
        canonical.execution_guard(); raise AssertionError('guard did not refuse')
    except RuntimeError:
        pass
    P = 'rebuttal/runs/l1b_lowrank_maps_20261107'
    cases = {('test', f'{P}/fits/4b_math_subset44_mapsdelta_r384_lr1e-3/export/model.safetensors', False): 'eval_test_authorized',
             ('dev', f'{P}/fits/4b_math_subset43_maps_r768_lr3e-5/export/model.safetensors', False): 'eval_dev_authorized',
             ('test', f'{P}/fits/4b_kicad_subset43_body_r16_lr1e-3_n512/export/model.safetensors', False): 's2_eval_authorized',
             ('test', 'rebuttal/runs/l1_lora_sweep_20261107/fits/4b_kicad_subset43_maps_full_lr1e-4/export/model.safetensors', False): 'ref_eval_authorized',
             ('test', f'{P}/preflight/4b_math_subset43_mapsdelta_r180_lr1e-3/export/model.safetensors', True): 'eval_preflight_authorized',
             ('test', None, False): 'eval_test_authorized'}
    for (split, ck, pf), key in cases.items():
        assert l1b_eval.checkpoint_cell(split, ck, pf) == key, (split, ck)
    for split, ck in [('dev', f'{P}/fits/4b_math_subset44_mapsdelta_r384_lr1e-3/export/model.safetensors'),
                      ('test', 'rebuttal/runs/l1_lora_sweep_20261107/fits/4b_math_subset43_maps_full_lr1e-4/export/model.safetensors'),
                      ('dev', f'{P}/fits/4b_kicad_subset43_body_r16_lr1e-3_n512/export/model.safetensors')]:
        try:
            l1b_eval.checkpoint_cell(split, ck, False); raise AssertionError(f'accepted {ck}')
        except SystemExit:
            pass
    return dict(code_map_equals_L1_template_plus_one=True, dev_case=dev_case['eval'])


@test
def t8_jobs():
    import l1b_jobs
    out = {}
    for stage in ['pca', 'fit_preflight', 'eval_preflight', 'sweep', 'dev', 'ref_eval', 's2_fit_preflight']:
        s = l1b_jobs.render(stage, 'node08', 4)
        out[stage] = dict(jobs=s['jobs'], gpu_h=s['estimated_gpu_hours'])
        for f in (PKG / 'jobs' / stage).glob('*.sbatch'):
            t = f.read_text()
            assert '--nodelist=node08' in t and '--account=priyesh.shukla' in t and '--partition=u22' in t and '--qos=high' in t
            assert 'l1b_node_check.py' in t and 'flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock' in t
            gpus = int(re.search(r'gres=gpu:(\d)', t).group(1)) if 'gres=gpu' in t else 0
            cpus = int(re.search(r'cpus-per-task=(\d+)', t).group(1)); minutes = int(re.search(r'--time=(\d+)', t).group(1))
            assert gpus or (cpus <= 2 and '--mem=16G' in t), f.name
            if f.name.startswith('fit_'):
                assert minutes == 25 and gpus == 2
            if f.name.startswith('dev_'):
                assert minutes == (45 if '_kicad_' in f.name else 15)
            if f.name.startswith('ref_'):
                assert minutes == (50 if '_kicad_' in f.name else 20)
        for g in s['plan']:
            assert len(g['lanes']) * max(1, g['gpus_per_job']) <= 4
    est = l1b_jobs.estimate(4)
    assert est['totals']['total']['gpu_hours'] <= 40, est['totals']
    for f in PKG.glob('*.py'):
        if f.name == 'l1b_tests.py':
            continue
        assert not re.search(r"\b(subprocess|os\.system|Popen)\b[^\n]*\b(sbatch|scancel|srun)\b", f.read_text()), f.name
    out['estimate'] = est['totals']
    return out


@test
def t9_selection_and_frontier():
    import l1b_select
    choose = l1b_select.l1_select.choose
    c = {'3e-5': dict(tps=100.0, tau=5.0), '1e-4': dict(tps=110.0, tau=5.5), '3e-4': dict(tps=109.0, tau=5.9), '1e-3': dict(tps=90.0, tau=6.5)}
    assert choose(c) == '3e-4'
    c['3e-4']['tps'] = 107.0
    assert choose(c) == '1e-4'
    import l1b_aggregate as agg
    T = agg.TARGETS['body_r128']
    curves = {'mapsdelta_r180': {d: {128: dict(x=1.0), 512: dict(x=0.99 * T[d]), 4096: dict(x=1.1 * T[d])} for d in DOMAINS},
              'body_r16': {d: {128: dict(x=1.0), 512: dict(x=1.01), 4096: dict(x=0.97 * T[d])} for d in DOMAINS},
              'body_r128': {d: {512: dict(x=T[d]), 4096: dict(x=T[d])} for d in DOMAINS}}
    reach, frontier = agg.reach_and_frontier(curves)
    assert reach['body_r128']['mapsdelta_r180'] == {**{d: 512 for d in DOMAINS}, 'hm': 512}
    assert reach['body_r128']['body_r16']['kicad'] is None and reach['body_r128']['body_r128']['hm'] == 512
    assert frontier['body_r128']['correction maps']['512']['hm'] == 25_600 * 180
    assert frontier['body_r128']['drafter LoRA']['512']['hm'] == 128 * 286_720
    assert frontier['body_r128']['drafter LoRA']['128']['hm'] is None
    l1_results = read(L1 / 'results.json')['arms']
    for t, v in agg.TARGETS.items():
        assert all(abs(v[d] - l1_results[t]['targets'][d]['x_native']) < 5e-4 for d in DOMAINS) and abs(v['hm'] - l1_results[t]['hm']) < 5e-4
    r = agg.readout(None, None)
    return dict(dev_readout_body_r128_kicad=r['dev']['body_r128']['kicad'], targets_match_L1=True)


def main():
    global TMP
    ap = argparse.ArgumentParser(); ap.add_argument('--tmp', required=True); ap.add_argument('--only', help='e.g. t3,t6 (debugging)')
    a = ap.parse_args()
    TMP = Path(a.tmp).resolve() / 'l1b_tests'
    assert ROOT not in TMP.parents, 'use a scratch directory outside the repository'
    TMP.mkdir(parents=True, exist_ok=True)
    try:
        only = set(a.only.split(',')) if a.only else None
        for fn in TESTS:
            if only is None or fn.__name__.split('_')[0] in only:
                run(fn)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    ok = all(r['passed'] for r in RESULTS) and len(RESULTS) == len(TESTS)
    if a.only is None:
        write(PKG / 'audit/cpu_tests.json', dict(passed=ok, results=RESULTS))
    print(('ALL CPU TESTS PASSED' if ok else 'CPU TESTS FAILED') if a.only is None else ('SELECTED TESTS PASSED' if all(r['passed'] for r in RESULTS) else 'SELECTED TESTS FAILED'))
    sys.exit(0 if all(r['passed'] for r in RESULTS) and (ok or a.only) else 1)


if __name__ == '__main__':
    main()
