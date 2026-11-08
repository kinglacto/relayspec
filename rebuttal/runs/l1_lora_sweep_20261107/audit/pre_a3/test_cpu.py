#!/usr/bin/env python3
"""CPU-only checks of the package (no CUDA, no Turing access, no job submission). Writes audit/cpu_tests.json.

  python3 test_cpu.py

T1 contract-level code diffs (verify_contracts.static): fit_lora AST, collect_missing substitutions, paper references.
T2 fit wrapper: the compiled module carries LR/KINDS, identity appends the LR tag, the guard refuses while the policy
   flags are false, PCA hashes are required before any fit, the transformation is a no-op at LR 1e-4.
T3 trainable parameter counts of all nine arms on the meta device with the unchanged historical classes
   (auf32/five_ba32 model.py) and PEFT 0.20: maps_full 32,768,000; maps_r128 3,276,800; fusion_delta 32,768,000;
   body_rN = 286,720 N (r11 3,153,920 ... r256 73,400,320); joint 69,468,160. Also checks the L3 ordering argument:
   building the identity maps BEFORE the LoRA injection would freeze them (PEFT marks only adapters trainable).
T4 dev split: builders reproduce Table 2; dev/reserve equal the first 128 candidates after the recorded exposure
   skips; dev = rows[0::2]; no overlap with Table 2, training subsets, or each other; file hashes recorded.
T5 evaluation wrapper: dev case swaps only the eval file (+ l1_split marker), test case equals the canonical case, the
   guard refuses while the policy flags are false.
T6 job rendering: every stage renders; <= 4 concurrent GPUs by construction; CPU-only jobs <= 2 CPUs; node08,
   account/partition/qos as the historical jobs; no Python file in the package calls sbatch/scancel/srun.
T8 selection rule on synthetic dev tables; dev contract = test contract with exactly 3 fields substituted.
T7 S1 wrappers compile; capture records for the reference manifests are well-formed (math/NanoCoder reused part,
   KiCad from the Turing-backup audit is checked on the node by stage_assets/s1_capture).
"""
import json
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l1 import (ROOT, X, DOMAINS, ARMS, KIND_PARAMS, BODY_PER_RANK, JOINT, read, sha, write)  # noqa: E402

RESULTS = []


def test(fn):
    try:
        info = fn(); RESULTS.append(dict(test=fn.__name__, passed=True, info=info)); print('PASS', fn.__name__, info if info else '')
    except Exception:  # noqa: BLE001
        RESULTS.append(dict(test=fn.__name__, passed=False, error=traceback.format_exc())); print('FAIL', fn.__name__); traceback.print_exc()
    return fn


@test
def t1_static_contracts():
    import verify_contracts
    assert verify_contracts.static()


@test
def t2_fit_wrapper():
    import l1_fit
    os.environ.pop('SLURM_JOB_ID', None)
    mod = l1_fit.build_module(3e-4)
    assert mod.LR == 3e-4 and mod.KINDS == l1_fit.PAPER_KINDS + l1_fit.NEW_KINDS and mod.__file__ == str(X / 'fit_lora.py')
    l1_fit.install(mod, 3e-4, 43)
    assert mod.identity('math', 43, 'body_r64') == 'math_subset43_body_r64_lr3e-4'
    assert mod.HERE == HERE
    for pf in (True, False):
        try:
            mod.execution_guard(preflight=pf); raise AssertionError('guard did not refuse')
        except RuntimeError as e:
            assert 'execution_policy.json' in str(e)
    if not (HERE / 'validation/pca_sha256.json').exists():
        try:
            mod.source_hashes(); raise AssertionError('source_hashes without PCA')
        except RuntimeError:
            pass
    import ast
    orig, new = l1_fit.transformed_tree()
    names = {n.id for n in ast.walk(new) if isinstance(n, ast.Name)} - {n.id for n in ast.walk(orig) if isinstance(n, ast.Name)}
    assert names == {'LR', 'KINDS'}, names
    return dict(new_names=sorted(names))


@test
def t3_param_counts():
    import torch
    import peft.import_utils
    import peft.tuners.lora.torchao as peft_torchao
    # local laptop only: its torchao 0.15 makes PEFT's optional torchao dispatcher raise; the node env has no such
    # conflict. Declaring torchao unavailable does not change how nn.Linear layers are wrapped.
    peft.import_utils.is_torchao_available = peft_torchao.is_torchao_available = lambda: False
    os.environ.update(SD_DOMAIN='math', SD_OBJECTIVE='auf', SD_ANCHORS='32')
    saved = {k: sys.modules.pop(k) for k in ('common', 'model') if k in sys.modules}
    sys.path.insert(0, str(ROOT / 'experiments/dflash_auf32_20260912'))
    import model as auf
    DFlash, _, _ = auf.load_upstream()
    from transformers import Qwen3Config
    from peft import LoraConfig, inject_adapter_in_model
    cfg = Qwen3Config.from_pretrained(auf.PAIR / 'draft'); cfg._attn_implementation = 'sdpa'
    body = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']

    def draft():
        with torch.device('meta'):
            d = DFlash(cfg).to(dtype=torch.bfloat16)
        d.requires_grad_(False); return d

    def trainable(d):
        return sum(p.numel() for p in d.parameters() if p.requires_grad)

    def lora(d, r):
        inject_adapter_in_model(LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0, bias='none', target_modules=body), d)
        return d
    counts = {}
    with torch.device('meta'):
        pass
    d = draft(); d.fc = auf.MapProjection(d.fc.weight, 0, False); counts['maps_full'] = trainable(d)
    d = draft()
    with torch.device('meta'):
        d.fc = auf.FullDelta(d.fc.weight)
    counts['fusion_delta'] = trainable(d)
    d = draft(); d.fc = auf.MapProjection(d.fc.weight, 128, True); counts['maps_r128'] = trainable(d)   # same shapes as PCA init
    for r in (11, 16, 64, 128, 256):
        counts[f'body_r{r}'] = trainable(lora(draft(), r))
    d = lora(draft(), 128); d.fc = auf.MapProjection(d.fc.weight, 0, False); counts[JOINT] = trainable(d)
    wrong = draft(); wrong.fc = auf.MapProjection(wrong.fc.weight, 0, False); lora(wrong, 128)
    frozen_maps = not any(p.requires_grad for p in wrong.fc.parameters())
    for k, v in counts.items():
        assert v == KIND_PARAMS[k], (k, v, KIND_PARAMS[k])
    assert BODY_PER_RANK * 11 == 3_153_920 and abs(11 * BODY_PER_RANK - 3_276_800) < abs(12 * BODY_PER_RANK - 3_276_800)
    assert frozen_maps, 'PEFT did not freeze pre-existing parameters; joint ordering argument would not hold'
    for k in ('common', 'model'):
        sys.modules.pop(k, None)
    sys.modules.update(saved); sys.path.remove(str(ROOT / 'experiments/dflash_auf32_20260912'))
    return dict(counts=counts, maps_before_lora_get_frozen=frozen_maps, r11_vs_maps_r128=11 * BODY_PER_RANK - 3_276_800)


@test
def t4_dev_split():
    import build_dev_split as b
    from transformers import AutoTokenizer
    prov = read(HERE / 'data/dev/dev_provenance.json')['domains']
    toks = {d: AutoTokenizer.from_pretrained(b.TOK[d], local_files_only=True) for d in DOMAINS}
    built = {'math': b.math_candidates(), 'kicad': b.kicad_candidates(), 'nanocoder': b.nanocoder_candidates(toks['nanocoder'])}
    info = {}
    for d in DOMAINS:
        rows, fields = built[d]
        ev = json.loads(b.EVAL[d].read_text())
        assert [r['group_id'] for r in rows[:128]] == [r['group_id'] for r in ev]
        skipped = set(prov[d]['skipped_ids'])
        keep = [r for r in rows[128:] if r['group_id'] not in skipped][:128]
        dev, res = keep[:64], keep[64:128]
        f = json.loads((HERE / f'data/dev/{d}_dev.json').read_text())
        assert sha(HERE / f'data/dev/{d}_dev.json') == prov[d]['sha256']
        assert [r['group_id'] for r in f[0::2]] == [r['group_id'] for r in dev] == prov[d]['dev_ids']
        assert [r['group_id'] for r in f[1::2]] == [r['group_id'] for r in res] == prov[d]['reserve_ids']
        assert all(set(r) == set(fields) for r in f) and len(f) == 128
        train = set()
        for s in (43, 44):
            train |= {r['group_id'] for r in read(X / f'prompt_data/4b_{d}_subset{s}.json')['rows']}
        ids = {r['group_id'] for r in f}
        assert not ids & {r['group_id'] for r in ev} and not ids & train and len(ids) == 128
        for r in dev:
            assert prov[d]['dev_prompt_token_ids'][r['group_id']] == b.render(toks[d], r['messages'])
        info[d] = dict(sha=prov[d]['sha256'][:12], skipped=len(skipped))
    return info


@test
def t5_eval_wrapper():
    for k in ('common', 'model', 'evaluate'):
        sys.modules.pop(k, None)
    import l1_eval
    sys.path.insert(0, str(X))
    os.environ.pop('SLURM_JOB_ID', None)
    a = SimpleNamespace(pair=None, size='4b', domain='kicad', task=None, method='mapped', temperature=0.)
    l1_eval.SPLIT = 'test'; test_case = l1_eval.resolve_case(a)
    assert test_case == l1_eval._canonical_case(a)
    l1_eval.SPLIT = 'dev'; dev_case = l1_eval.resolve_case(a)
    diff = {k for k in set(dev_case) | set(test_case) if dev_case.get(k) != test_case.get(k)}
    assert diff == {'eval', 'l1_split'} and dev_case['eval'].endswith('data/dev/kicad_dev.json')
    for pf in (True, False):
        try:
            l1_eval.execution_guard(preflight=pf); raise AssertionError('guard did not refuse')
        except RuntimeError:
            pass
    return dict(test_case=test_case['eval'], dev_case=dev_case['eval'])


@test
def t6_jobs():
    import make_jobs
    out = {}
    for stage in ['stage', 's1_preflight', 's1', 'fit_preflight', 'eval_preflight', 'sweep', 'dev']:
        s = make_jobs.render(stage, 'node08', 4)
        out[stage] = dict(jobs=s['jobs'], gpu_h=s['estimated_gpu_hours'])
        for f in (HERE / 'jobs' / stage).glob('*.sbatch'):
            t = f.read_text()
            assert '--nodelist=node08' in t and '--account=priyesh.shukla' in t and '--partition=u22' in t and '--qos=high' in t
            gpus = int(re.search(r'gres=gpu:(\d)', t).group(1)) if 'gres=gpu' in t else 0
            cpus = int(re.search(r'cpus-per-task=(\d+)', t).group(1))
            assert gpus or cpus <= 2, f.name
            assert 'rebuttal/runs/l1_lora_sweep_20261107/' in t
        for g in s['plan']:
            assert len(g['lanes']) * max(1, g['gpus_per_job']) <= 4
    for f in HERE.glob('*.py'):
        if f.name in ('test_cpu.py',):
            continue
        code = f.read_text()
        assert not re.search(r"\b(subprocess|os\.system)\b.*\b(sbatch|scancel|srun)\b", code), f.name
    return out


@test
def t7_s1_wrappers():
    import s1_generate
    compile(s1_generate.substituted_source(), str(s1_generate.SOURCE), 'exec')
    import s1_capture
    recs = s1_capture.preflight_records('math')
    assert len(recs) == 3 and all(r['full_ids'] == r['prompt_token_ids'] + r['output_ids'] for r in recs)
    m = s1_capture.reference_manifest('nanocoder', 43)
    reused = sum('dflash_decay32' in i['path'] for i in m['items'])
    import gzip
    bundle = json.load(gzip.open(ROOT / 'experiments/eagle_repeats_20260925/tokens/nanocoder_reused.json.gz', 'rt'))
    assert all(i['id'] in bundle for i in m['items'] if 'dflash_decay32' in i['path'])
    return dict(math_preflight_records=len(recs), nanocoder43_reused_in_bundle=reused)


@test
def t8_selection_and_dev_contract():
    import select_lr
    c = {'3e-5': dict(tps=100.0, tau=5.0), '1e-4': dict(tps=110.0, tau=5.5), '3e-4': dict(tps=109.0, tau=5.9), '1e-3': dict(tps=90.0, tau=6.5)}
    assert select_lr.choose(c) == '3e-4'                     # within 2% of best -> higher tau wins
    c['3e-4']['tps'] = 107.0
    assert select_lr.choose(c) == '1e-4'                     # 2.7% below best -> not tied
    c2 = {'1e-4': dict(tps=100.0, tau=5.0), '3e-4': dict(tps=99.0, tau=5.0)}
    assert select_lr.choose(c2) == '1e-4'                    # equal tau -> higher TPS
    assert select_lr.choose({}) is None
    import audit_evals, glob
    f = sorted(glob.glob(str(X / 'evaluations/*/part0.json')))
    ref = next(json.loads(Path(x).read_text())['contract'] for x in f
               if 'kicad' in (json.loads(Path(x).read_text())['contract']['case'].get('adapter') or ''))
    dev = audit_evals.dev_template(ref, 'kicad')
    import verify_contracts
    a, b = verify_contracts.flat(dev), verify_contracts.flat(ref)
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    assert diff == ['case.eval', 'case.l1_split', 'eval_sha'], diff
    return dict(dev_contract_diff=diff)


if __name__ == '__main__':
    ok = all(r['passed'] for r in RESULTS)
    write(HERE / 'audit/cpu_tests.json', dict(passed=ok, results=RESULTS))
    print('ALL CPU TESTS PASSED' if ok else 'CPU TESTS FAILED')
    sys.exit(0 if ok else 1)
