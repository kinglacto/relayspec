#!/usr/bin/env python3
"""Build the code bundle that recreates the canonical evaluator's repository subset on a compute node
(node scratch was purged after 2026-09-26). CPU only.

Members: source files only (no results, measurements or caches) of
  experiments/paper_expansion_20260919        canonical evaluator (evaluate.py, common.py, ...)
  experiments/dflash_phase2_20260913          pair configs, prompt workloads, runtime/assets/interfaces, T4 bridge
  experiments/dflash_transformers_20260912/upstream   pinned DFlash Transformers implementation
  experiments/dflash_lora_objective_20260907/upstream/SpecForge  (referenced by the T4 bridge paths)
  rebuttal/runs/<package>                     rebuttal wrappers, cohorts, policies, releases (passed with --package)
Then verifies the import closure: the bundle is extracted to a temporary directory and the evaluator's
full import chain (including the T4 tokenizer bridge) is imported from there with no access to the repo.
Writes dist/code_bundle.tar and its sha256.
"""
import argparse, hashlib, os, subprocess, sys, tarfile, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC_EXT = {'.py', '.json', '.jsonl', '.txt', '.toml', '.cfg', '.yaml', '.yml', '.sh', '.jinja', '.md'}
TREES = [
    ('experiments/paper_expansion_20260919', 1, {'.py'}),
    ('experiments/dflash_phase2_20260913', 1, {'.py'}),
    ('experiments/dflash_phase2_20260913/configs', None, SRC_EXT),
    ('experiments/dflash_phase2_20260913/data/workloads', None, SRC_EXT),
    ('experiments/dflash_phase2_20260913/t4', 1, {'.py'}),
    ('experiments/dflash_phase2_20260913/t4/upstream', None, SRC_EXT),
    ('experiments/dflash_transformers_20260912/upstream', None, SRC_EXT),
    ('experiments/dflash_lora_objective_20260907/upstream/SpecForge', None, {'.py', '.toml', '.cfg', '.txt', '.json'}),
    # original matched-domain harnesses (the paper's same-dataset cells), loaded unmodified by e2a_eval_matched.py
    ('experiments/dflash_matched_domain_20260922', 1, {'.py'}),
    ('experiments/dflash_matched_domain_t2_t4_20260923', 1, {'.py'}),
    ('experiments/dflash_matched_domain_seed_extension_t2_t4_20260924', 1, {'.py'}),
    # E2b: the capture's 25% position sampler loads the 50% sampler (unchanged paper code)
    ('experiments/dflash_mse25_20260914', 1, {'.py'}),
    ('experiments/dflash_mse50_20260914', 1, {'.py'}),
    # L1: LoRA-target fit/collection code, prompt pools, cache inventory and surviving token records (unchanged)
    ('experiments/dflash_auf32_20260912', 1, {'.py'}), ('experiments/dflash_five_ba32_20260912', 1, {'.py'}),
    ('experiments/dflash_lora_pilot_20260906', 1, {'.py'}), ('experiments/paper_expansion_20260919/prompt_data', 1, {'.json'}),
    ('experiments/paper_expansion_20260919/cache_inventory', 1, {'.json'}), ('experiments/eagle_repeats_20260925/tokens', 1, {'.gz'}),
    # T1 objectives (S2/E10/E6/E5): the paper's T1 sweep loop, setup, worker bootstrap and mse25 configs (unchanged)
    ('experiments/dflash_phase2_20260913/t1_sweep', 1, {'.py'}), ('experiments/dflash_phase2_20260913/setup', 1, {'.json'}),
    ('experiments/dflash_phase2_20260913/worker_bootstrap', 1, {'.py'}), ('experiments/dflash_mse25_20260914', 1, {'.json'}),
    # E9/L8 (new LoRA targets): DFlash-ready setup records (unchanged)
    ('experiments/dflash_ready_20260913/setup', 1, {'.json'}), ('experiments/dflash_ready_20260913/setup/qwen8b_data', 1, {'.json'}),
    # E9 stage_adapters.py reads the pinned model hashes of the node-staging package
    ('rebuttal/runs/node_stage_20261106', 1, {'.json'}),
    # E3b (T2 mixed fit): the paper's Table 5 Spec-Bench shard files, used unchanged
    ('experiments/specbench_t1_20260925/data/shards', 1, {'.json'}),
    # L6: the paper's closed-form (least-squares) solver, unchanged
    ('experiments/dflash_matched_domain_closed_form_20260924', 1, {'.py'}),
    # L6b (L6 Amendment A3): the paper's rectangular-identity initializer (identity retry train.py identity_maps), unchanged
    ('experiments/dflash_identity_20260915', 1, {'.py'}),
    # L9 (serving): the paper's Figure 4 deployment harness and runtimes, unchanged
    ('experiments/dflash_peak_deployment_20260912', 1, {'.py'}), ('experiments/dflash_peak_deployment_20260912/setup/runtime', 1, {'.py'}),
    ('experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime', 1, {'.py'}),
    # L7 (EAGLE-3): the paper's EAGLE-3 fit/eval/capture code and the EAGLE environment setup, unchanged
    ('experiments/phase1_eagle_auf_20260916', 1, {'.py'}), ('experiments/phase1_extensions_20260916', 1, {'.py'}),
    ('experiments/dflash_extensions_20260916', 1, {'.py'}), ('experiments/dflash_reconstruction_20260913', 1, {'.py'}),
    ('experiments/dflash_ready_20260913', 1, {'.sh'}), ('experiments/dflash_ready_20260913/compat/EAGLE', None, {'.py'}),
    # X5 (Qwen3-8B LoRA LR sweep): the paper's 8B model/objective/common (fit_lora.load_model(size='8b')), unchanged
    ('experiments/dflash_qwen8b_20260913', 1, {'.py'}),
]
SKIP_PARTS = {'__pycache__', '.git', 'results', 'measurements', 'outputs', 'cache', 'runs', 'logs'}
MAX_BYTES = 8 << 20

IMPORT_CHECK = r'''
import sys, importlib.util
from pathlib import Path
root = Path.cwd()
sys.path.insert(0, str(root / 'experiments/paper_expansion_20260919'))
import evaluate, common                       # canonical evaluator and its helpers
sys.path.insert(0, str(root / 'experiments/dflash_transformers_20260912/upstream'))
from dflash.model import DFlashDraftModel, dflash_generate
from dflash.benchmark import stop_token_ids
for h in ['experiments/dflash_matched_domain_20260922/evaluate_matched.py',
          'experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py',
          'experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/evaluate_matched.py']:
    s = importlib.util.spec_from_file_location('h_' + h.split('/')[1], root / h); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    assert callable(m.main) and callable(m.checkpoint)
del sys.modules['common']
old = root / 'experiments/dflash_phase2_20260913'; sys.path.insert(0, str(old))
from runtime import TargetFacade
from assets import embeddings_head
sys.path.insert(0, str(old / 't4'))
spec = importlib.util.spec_from_file_location('expansion_bridge', old / 't4/generation.py')
bridge = importlib.util.module_from_spec(spec); spec.loader.exec_module(bridge)
assert callable(bridge.cross_generate)
for pkg in sys.argv[1:]:
    w = root / pkg
    for f in list(w.glob('*_eval.py')) + list(w.glob('*_eval_matched.py')):
        s = importlib.util.spec_from_file_location('w_' + f.stem, f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
print('IMPORT_CHECK_OK')
'''


def members(packages):
    out = []
    for rel, depth, exts in TREES:
        base = ROOT / rel
        assert base.is_dir(), rel
        for p in sorted(base.rglob('*')):
            if not p.is_file() or p.suffix not in exts or p.stat().st_size > MAX_BYTES:
                continue
            parts = p.relative_to(base).parts
            if depth is not None and len(parts) > depth:
                continue
            if SKIP_PARTS & set(parts[:-1]):
                continue
            out.append(str(p.relative_to(ROOT)))
    for pkg in packages:
        for p in sorted((ROOT / pkg).rglob('*')):
            if p.is_file() and not ({'dist', '__pycache__', 'sources', 'exposure', 'evaluations', 'preflight_eval'} & set(p.relative_to(ROOT / pkg).parts)):
                out.append(str(p.relative_to(ROOT)))
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--package', action='append', default=[], help='repo-relative rebuttal package to include')
    a = ap.parse_args()
    files = members(a.package)
    (HERE / 'dist').mkdir(exist_ok=True)
    out = HERE / 'dist/code_bundle.tar'
    with tarfile.open(out, 'w') as t:
        for m in files:
            t.add(ROOT / m, arcname=m)
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(out) as t:
            t.extractall(tmp)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        r = subprocess.run([sys.executable, '-c', IMPORT_CHECK, *a.package], cwd=tmp, env=env,
                           capture_output=True, text=True)
        if 'IMPORT_CHECK_OK' not in r.stdout:
            print(r.stdout[-3000:], r.stderr[-6000:])
            raise SystemExit('import closure check FAILED')
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (HERE / 'dist/code_bundle.tar.sha256').write_text(f'{digest}  code_bundle.tar\n')
    print(out, len(files), 'files', out.stat().st_size // 1024, 'KiB', digest, 'IMPORT_CHECK_OK')


if __name__ == '__main__':
    main()
