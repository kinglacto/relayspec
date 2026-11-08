#!/usr/bin/env python3
"""CPU staging job (2 cores, network) for the EAGLE-3 stack on node08, whose scratch no longer holds it (verified
read-only 2026-11-07: no experiments/dflash_ready_20260913, no .venv-eagle, no model_staging/eagle3_qwen3_4b).

  python rebuttal/runs/l7_eagle_lora_20261107/l7_stage.py          (inside Slurm, main venv, HF online)

1. EAGLE compatibility venv: the UNCHANGED experiments/dflash_ready_20260913/setup_eagle_env.sh (pinned), with
   BASE_PYTHON = the main venv (the relocated opsd venv that built the original overlay) and EAGLE_WHEEL_DIR = the original
   offline wheels (~/spec_decode/ready_stage_20260913/wheels, sha256 pinned). Skipped if the venv exists and already reports
   the pinned versions. The installed versions are recorded and must equal ENVIRONMENT.md's overlay.
2. EAGLE-3 drafter AngelSlim/Qwen3-4B_eagle3 at revision fd331e59 -> model_staging/eagle3_qwen3_4b (= setup/qwen4b.json
   'eagle'); every file's sha256 must equal the 2026-09-13 download manifest. Existing verified files are kept.
3. Evaluator gate-id files (the paper evaluator's preflight prompts) copied from transfer_staging into
   experiments/dflash_auf32_20260912/setup/ if absent; all nine prompt files must have their pinned sha256 (eval/train were
   staged by L1).
4. The Table 13 seed-42 exports (math, NanoCoder) and their original release receipts copied from
   ~/spec_decode/eagle_seed42_stage into repro/seed42/ (sha256-checked) for the environment-reproduction gate.
Writes stage/l7_stage_receipt.json. Never overwrites an existing file with different content.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l7 as C  # noqa: E402

VENV = C.READY / '.venv-eagle'


def eagle_versions():
    py = C.ROOT / C.EAGLE_PY
    if not py.exists():
        return None
    code = ('import importlib.metadata as m, json; print(json.dumps({n: m.version(n) for n in '
            '["transformers","peft","accelerate","tokenizers","huggingface-hub","torch"]}))')
    r = subprocess.run([str(py), '-c', code], capture_output=True, text=True)
    return __import__('json').loads(r.stdout) if r.returncode == 0 else None


def stage_venv():
    for name, want in C.WHEEL_SHA.items():
        assert C.sha(Path(C.WHEELS) / name) == want, name
    v = eagle_versions()
    if v is None:
        env = dict(os.environ, BASE_PYTHON=C.PY, EAGLE_WHEEL_DIR=C.WHEELS, PYTHONNOUSERSITE='1')
        subprocess.run(['bash', str(C.READY / 'setup_eagle_env.sh')], check=True, env=env)
        v = eagle_versions()
    assert v and all(v[k] == want for k, want in C.EAGLE_VERSIONS.items()), v
    base_torch = subprocess.run([C.PY, '-c', 'import torch; print(torch.__version__)'], capture_output=True, text=True).stdout.strip()
    assert v['torch'] == base_torch, (v['torch'], base_torch)
    return v


def stage_eagle():
    dest = C.ROOT / C.read(C.READY / 'setup/qwen4b.json')['eagle']
    dest.mkdir(parents=True, exist_ok=True)
    missing = [f for f, s in C.EAGLE_FILES.items() if not (dest / f).is_file() or C.sha(dest / f) != s]
    if missing:
        from huggingface_hub import hf_hub_download
        for f in missing:
            assert not (dest / f).exists(), f'{dest / f} exists with another sha256; refusing to overwrite'
            hf_hub_download(C.EAGLE_REPO, f, revision=C.EAGLE_REVISION, local_dir=str(dest))
    got = {f: C.sha(dest / f) for f in C.EAGLE_FILES}
    assert got == C.EAGLE_FILES, got
    return dict(path=str(dest.relative_to(C.ROOT)), files=got, downloaded=missing)


def stage_setup_files():
    copied = []
    for name, want in C.SETUP_FILES.items():
        dest = C.SETUP / name
        if not dest.exists() and name.endswith('_gate_ids.json'):
            src = Path(C.GATE_IDS_SRC) / name
            assert C.sha(src) == want, name
            shutil.copyfile(src, dest.with_suffix('.tmp')); dest.with_suffix('.tmp').replace(dest); copied.append(name)
        assert C.sha(dest) == want, name
    return copied


def stage_seed42():
    out = PKG / 'repro/seed42'
    for rel, want in C.SEED42_FILES.items():
        dest = out / rel
        if not dest.exists():
            src = Path(C.SEED42_SRC) / rel
            assert C.sha(src) == want, rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest.with_suffix('.tmp')); dest.with_suffix('.tmp').replace(dest)
        assert C.sha(dest) == want, rel
    return sorted(C.SEED42_FILES)


def main():
    C.guard('stage_authorized')
    C.verify_pins('stage')
    receipt = dict(venv=stage_venv(), eagle=stage_eagle(), setup_copied=stage_setup_files(), seed42=stage_seed42(),
                   compat_tree=C.COMPAT_TREE_SHA, job=os.environ.get('SLURM_JOB_ID'))
    C.write(PKG / 'stage/l7_stage_receipt.json', receipt)
    print('L7_STAGED_OK', receipt['venv'])


if __name__ == '__main__':
    main()
