"""RelaySpec on Modal: Turing-equivalent image, model/results volumes, generic GPU runners.

Entry points (run from the repo root, /home/yashas/spec_decode):
  modal run modal_setup/relayspec_modal.py::stage --names dflash_qwen3_4b/target,dflash_qwen3_4b/draft
  modal run modal_setup/relayspec_modal.py::smoke                      # L40S DFlash smoke (16 prompts)
  modal run modal_setup/relayspec_modal.py::ddp                        # 2x H100 NCCL/DDP hello world
  modal run [--detach] modal_setup/relayspec_modal.py::run --gpu L40S --name my_eval --cmd "python ..."
  modal run [--detach] modal_setup/relayspec_modal.py::run --gpu H100:2 --name my_fit --cmd "torchrun --nproc_per_node 2 ..."

Container layout:
  /tmp/yashas.kotre/spec_decode   repo subset (same path as Turing compute nodes, so evaluate.py's
                                  contract keys, which embed absolute asset paths, are unchanged)
    model_staging -> /models/model_staging   (symlink into the relayspec-models volume)
  /models  relayspec-models volume (model_staging/<pair>/<role>/..., hf_home/)
  /work    relayspec-work volume  (results/<run name>/..., code/<sha>.tar)
Env at launch: RELAYSPEC_PACKAGES=rebuttal/runs/<pkg>[,...] adds rebuttal packages to the code
bundle; RELAYSPEC_EXTRA=path[,path...] adds extra repo files/directories (e.g. setup data).
"""
import hashlib, io, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
APP_NAME = 'relayspec-modal'
REMOTE_ROOT = '/tmp/yashas.kotre/spec_decode'
CODE_TAR_REMOTE = '/opt/relayspec/code.tar'
BUILD_DIR = HERE / '.build'

app = modal.App(APP_NAME)
models_vol = modal.Volume.from_name('relayspec-models', create_if_missing=True)
work_vol = modal.Volume.from_name('relayspec-work', create_if_missing=True)
VOLUMES = {'/models': models_vol, '/work': work_vol}


def _code_tar() -> Path:
    """Local only: tar the canonical code-bundle members (+ modal_setup, packages, extras)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('bcb', REPO / 'rebuttal/runs/node_stage_20261106/build_code_bundle.py')
    bcb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bcb)
    packages = [p for p in os.environ.get('RELAYSPEC_PACKAGES', '').split(',') if p]
    files = set(bcb.members(packages))
    files |= {str(p.relative_to(REPO)) for p in HERE.glob('*.py')}
    for extra in [e for e in os.environ.get('RELAYSPEC_EXTRA', '').split(',') if e]:
        base = REPO / extra
        items = [base] if base.is_file() else [q for q in base.rglob('*') if q.is_file() and '__pycache__' not in q.parts]
        files |= {str(q.relative_to(REPO)) for q in items}
    BUILD_DIR.mkdir(exist_ok=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as tf:
        for rel in sorted(files):
            info = tf.gettarinfo(str(REPO / rel), arcname=rel)
            info.mtime = 0; info.uid = info.gid = 0; info.uname = info.gname = ''
            with open(REPO / rel, 'rb') as fh:
                tf.addfile(info, fh)
    out = BUILD_DIR / 'code.tar'
    data = buf.getvalue()
    if not out.exists() or out.read_bytes() != data:
        out.write_bytes(data)
    return out


# ---------------------------------------------------------------- image
TORCH_INDEX = 'https://download.pytorch.org/whl/cu129'
env_image = (
    modal.Image.debian_slim(python_version='3.12')
    .apt_install('git', 'build-essential', 'curl', 'procps')
    .uv_pip_install('torch==2.13.0+cu129', 'torchvision==0.28.0+cu129', 'torchaudio==2.11.0+cu129',
                    'torchcodec==0.16.0+cu129', index_url=TORCH_INDEX, extra_options='--no-deps')
    .uv_pip_install(requirements=[str(HERE / 'requirements_turing.txt')],
                    extra_index_url='https://flashinfer.ai/whl/cu129',
                    find_links='https://flashinfer.ai/whl/flashinfer-cubin/',
                    extra_options='--no-deps --index-strategy unsafe-best-match')
    .env({'HF_HOME': '/models/hf_home', 'TOKENIZERS_PARALLELISM': 'false', 'PYTHONUNBUFFERED': '1'})
)
image = env_image.add_local_file(str(_code_tar()), CODE_TAR_REMOTE) if modal.is_local() else env_image


# ---------------------------------------------------------------- helpers (container side)
def _prepare_repo():
    root = Path(REMOTE_ROOT)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    with tarfile.open(CODE_TAR_REMOTE) as tf:
        tf.extractall(root)
    Path('/models/model_staging').mkdir(parents=True, exist_ok=True)
    (root / 'model_staging').symlink_to('/models/model_staging')
    return root


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: str, name: str, env: dict | None = None):
    root = _prepare_repo()
    dest = Path('/work/results') / name
    dest.mkdir(parents=True, exist_ok=True)
    code_sha = _sha(CODE_TAR_REMOTE)
    code_copy = Path('/work/code') / f'{code_sha}.tar'
    if not code_copy.exists():
        code_copy.parent.mkdir(parents=True, exist_ok=True); shutil.copy(CODE_TAR_REMOTE, code_copy)
    start = time.time()
    meta = dict(cmd=cmd, name=name, code_tar_sha256=code_sha, started_unix=start,
                modal_task_id=os.environ.get('MODAL_TASK_ID'), gpu=(env or {}).get('RELAYSPEC_GPU'))
    full_env = {**os.environ, **(env or {})}
    with open(dest / 'log.txt', 'a') as log:
        proc = subprocess.Popen(['bash', '-lc', cmd], cwd=root, env=full_env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line); log.write(line)
        rc = proc.wait()
    # persist every repo file created/modified by the command (results, checkpoints, logs)
    saved = []
    for p in root.rglob('*'):
        if p.is_symlink() or not p.is_file() or 'model_staging' in p.relative_to(root).parts[:1]:
            continue
        if p.stat().st_mtime >= start - 1:
            rel = p.relative_to(root); (dest / 'repo' / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest / 'repo' / rel); saved.append(str(rel))
    meta.update(returncode=rc, seconds=round(time.time() - start, 2), saved_files=saved)
    (dest / 'run_meta.json').write_text(json.dumps(meta, indent=1) + '\n')
    work_vol.commit()
    return meta


# ---------------------------------------------------------------- functions
# One Modal function per GPU shape (Modal fixes the GPU per function). 24 h max per call.
_GPU_KW = dict(image=image, volumes=VOLUMES, timeout=24 * 3600)


@app.function(gpu='L40S', **_GPU_KW)
def run_l40s(cmd: str, name: str, env: dict | None = None):
    return _run(cmd, name, {**(env or {}), 'RELAYSPEC_GPU': 'L40S'})


@app.function(gpu='A100-80GB', **_GPU_KW)
def run_a100_80gb(cmd: str, name: str, env: dict | None = None):
    return _run(cmd, name, {**(env or {}), 'RELAYSPEC_GPU': 'A100-80GB'})


@app.function(gpu='H100', **_GPU_KW)
def run_h100(cmd: str, name: str, env: dict | None = None):
    return _run(cmd, name, {**(env or {}), 'RELAYSPEC_GPU': 'H100'})


@app.function(gpu='A100-80GB:2', **_GPU_KW)
def run_a100_80gb_x2(cmd: str, name: str, env: dict | None = None):
    return _run(cmd, name, {**(env or {}), 'RELAYSPEC_GPU': 'A100-80GB:2'})


@app.function(gpu='H100:2', **_GPU_KW)
def run_h100_x2(cmd: str, name: str, env: dict | None = None):
    return _run(cmd, name, {**(env or {}), 'RELAYSPEC_GPU': 'H100:2'})


RUNNERS = {'L40S': run_l40s, 'A100-80GB': run_a100_80gb, 'H100': run_h100,
           'A100-80GB:2': run_a100_80gb_x2, 'H100:2': run_h100_x2}


@app.function(image=image, volumes=VOLUMES, cpu=4, memory=8192, timeout=3 * 3600)
def stage_models(receipt: dict, names: list[str]):
    """Download pinned HF files listed in the Turing staging receipt and verify their sha256."""
    from huggingface_hub import hf_hub_download
    report = {}
    for name in names:
        entry = receipt[name]
        d = Path('/models/model_staging') / name
        d.mkdir(parents=True, exist_ok=True)
        rows = {}
        for fname, want in entry['files'].items():
            p = d / fname
            if p.exists() and _sha(p) == want:
                rows[fname] = 'ok (cached)'; continue
            try:
                hf_hub_download(entry['repo'], fname, revision=entry['revision'], local_dir=str(d))
            except Exception as e:  # noqa: BLE001
                rows[fname] = f'download failed: {type(e).__name__}: {str(e)[:200]}'; continue
            got = _sha(p)
            rows[fname] = 'ok' if got == want else f'SHA MISMATCH {got}'
        shutil.rmtree(d / '.cache', ignore_errors=True)
        (d / 'modal_stage_receipt.json').write_text(json.dumps(dict(repo=entry['repo'], revision=entry['revision'], files=rows), indent=1))
        report[name] = rows
        print(name, json.dumps(rows), flush=True)
    models_vol.commit()
    return report


# ---------------------------------------------------------------- local entrypoints
def _show(meta):
    print(json.dumps({k: v for k, v in meta.items() if k != 'saved_files'}, indent=1))
    print('saved files:', len(meta.get('saved_files', [])), '-> volume relayspec-work:/results/' + meta['name'])


@app.local_entrypoint()
def stage(names: str = 'dflash_qwen3_4b/target,dflash_qwen3_4b/draft',
          receipt: str = str(HERE / 'turing_rebuttal_stage_receipt.json')):
    print(json.dumps(stage_models.remote(json.loads(Path(receipt).read_text()), names.split(',')), indent=1))


@app.local_entrypoint()
def smoke(n: int = 16, cap: int = 256, name: str = ''):
    name = name or time.strftime('smoke_l40s_%Y%m%d_%H%M%S')
    t = time.time()
    meta = run_l40s.remote(f'python modal_setup/smoke_dflash.py --n {n} --cap {cap} --out smoke_dflash_result.json', name)
    meta['wall_seconds_incl_startup'] = round(time.time() - t, 1); _show(meta)


@app.local_entrypoint()
def ddp(gpu: str = 'H100:2', name: str = ''):
    name = name or time.strftime('ddp_hello_%Y%m%d_%H%M%S')
    t = time.time()
    meta = RUNNERS[gpu].remote(
        'nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; (nvidia-smi topo -m || true); '
        'timeout 300 torchrun --standalone --nproc_per_node 2 modal_setup/ddp_hello.py', name)
    meta['wall_seconds_incl_startup'] = round(time.time() - t, 1); _show(meta)


@app.local_entrypoint()
def run(cmd: str, gpu: str = 'L40S', name: str = ''):
    """gpu: one of L40S, A100-80GB, H100, A100-80GB:2, H100:2. Wrap cmd in `timeout` to bound cost."""
    name = name or time.strftime('run_%Y%m%d_%H%M%S')
    t = time.time()
    meta = RUNNERS[gpu].remote(cmd, name)
    meta['wall_seconds_incl_startup'] = round(time.time() - t, 1); _show(meta)
