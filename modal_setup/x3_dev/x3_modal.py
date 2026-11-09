"""X3 dev-split evaluations (EAGLE-3 learning-rate sweep) on Modal L40S, 2026-11-09. Only tau matters (deterministic).

Separate Modal app `relayspec-x3dev` (own billing filter) and own volume `relayspec-x3dev` mounted at /x3:
  /x3/inputs/gate/<aid>/math/export/{model.safetensors,config.json}  the 2-update gate export (copied from node08, sha checked)
  /x3/inputs/fc/<aid>__<d>.{fc,hdr,json}  header + fc.weight byte range of each released export (fetch_fc.py)
  /x3/inputs/setup/<d>_{train,gate_ids}.json   the evaluator's warmup / gate-id prompt files (pinned sha256)
  /x3/adapters/{kicad,nanocoder}/        the in-repo target adapters (sha256 equal to node08's)
  /x3/model_staging/eagle3_qwen3_4b/     AngelSlim/Qwen3-4B_eagle3 @ fd331e59 (HF, sha256 = common_l7.EAGLE_FILES)
  /x3/results/<run>/                     measurement JSON (copied every 60 s and at the end) + run_meta.json
Target Qwen3-4B and the math adapter come from the existing `relayspec-models` volume (read only here).

Image = relayspec_modal.env_image (exact Turing main-venv freeze) + the EAGLE compatibility overlay
(transformers 4.53.3, peft 0.15.2, accelerate 1.9.0, tokenizers 0.21.4, huggingface-hub 0.36.0 installed --no-deps with
the sha256 of the original offline wheels, common_l7.WHEEL_SHA), i.e. the same package closure as node08's .venv-eagle.

Each cell runs the UNCHANGED rebuttal/runs/x3_eagle_lr_20261109/x3_eval.py (L7 evaluator chain + dev substitution,
--workers 2 --worker 0 = 64 dev prompts) with SLURM_JOB_ID=modal-$MODAL_TASK_ID (user-approved). Exports are recreated by
splicing the released fc.weight bytes into the gate-export template; the full-file sha256 must equal the eval release's
export_sha256 (x3_eval.py checks it again).

  modal run modal_setup/x3_dev/x3_modal.py::stage                         (CPU: EAGLE-3 download + sha check)
  modal run modal_setup/x3_dev/x3_modal.py::launch --gatecheck maps_lr1e-3 (parity gate, waits)
  modal run --detach modal_setup/x3_dev/x3_modal.py::launch --cells released   (every released, fetched, not-yet-done cell)
  modal run --detach modal_setup/x3_dev/x3_modal.py::launch --cells maps_lr1e-4:math,direct_lr3e-4:kicad
"""
import hashlib, io, json, os, shutil, subprocess, sys, tarfile, threading, time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] if modal.is_local() else Path('/')
APP_NAME = 'relayspec-x3dev'
REMOTE_ROOT = '/tmp/yashas.kotre/spec_decode'
CODE_TAR_REMOTE = '/opt/relayspec/code.tar'
PKG_REL = 'rebuttal/runs/x3_eagle_lr_20261109'
L7_REL = 'rebuttal/runs/l7_eagle_lora_20261107'
TURING_GATE_EXPORT_SHA = {'maps_lr1e-3': 'c80a0171c915df958aaec1b2748afbabfc16bb4840865d04222f919a41be9905',
                          'direct_lr1e-3': 'c63b1f57ac2e2b67b690cc6d851c2d3f030639dedbba227c5ca9a5237679bb87'}
ADAPTER_SHA = {   # sha256sum on node08 scratch == local repo copy (checked 2026-11-09)
    'kicad': {'adapter_config.json': '2423f56bc3da3d7e57e5e068d37eedb61e3458b8e671ee473345edc0c276cb18',
              'adapter_model.safetensors': 'e34767db26fc91e0cab56bd4f1c454554f51932a2719e04db1bf394c69c4be9e',
              'chat_template.jinja': 'a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8',
              'tokenizer_config.json': '47bfa3e7727312946b29ac10d6dd0672d63cf7815b2a160b9523872040d2e536',
              'tokenizer.json': 'e946ac23b6a68f7a2abbe7b3c22190673c6d3d159b85305268db51b2729ac68a'},
    'nanocoder': {'adapter_config.json': '9feee8c004aa5479216942d210876837641f801dd46c1b7109aa5f208795c15d',
                  'adapter_model.safetensors': 'be16c5e8b90c335340029fca84e2d4f5fd9a70dfe91e7425b5fb7f945ec13e72',
                  'chat_template.jinja': '96fd16d36fb085260f9eb1e717b2c4e6e8b9e75a5e6504f66c8d6b128d82784d',
                  'tokenizer_config.json': 'b17c8a8c295ca68d7e8bf1ebdce6644666fa91dfe69dfa4bec85d918d33dcbcd',
                  'tokenizer.json': '476870a1f2fb6f6a2759a6ede2383bf9d5d738f17844563b65c91965b722ae09'},
}
ADAPTER_DIRS = {'kicad': 'experiments/dflash_kicad_mechanism_20260908/adapter',
                'nanocoder': 'experiments/dflash_nanocoder_20260909/adapter'}
TIMEOUT = {'math': 3600, 'nanocoder': 3600, 'kicad': 4 * 3600}
SHARDS = 16                     # sharded mode: --workers 16, the 8 even k (union = rows[0::2])

app = modal.App(APP_NAME)
models_vol = modal.Volume.from_name('relayspec-models')
x3_vol = modal.Volume.from_name('relayspec-x3dev', create_if_missing=True)


def _code_tar() -> Path:
    """Local only: exactly the files the EAGLE evaluator chain needs (no adapters/weights; those live on volumes)."""
    files = set()
    for pkg in (PKG_REL, L7_REL):
        files |= {str(p.relative_to(REPO)) for p in (REPO / pkg).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    files |= {'experiments/phase1_eagle_auf_20260916/evaluate.py', 'experiments/phase1_eagle_auf_20260916/train.py',
              'experiments/phase1_extensions_20260916/evaluate.py', 'experiments/phase1_extensions_20260916/modules.py',
              'experiments/phase1_extensions_20260916/capture_eagle.py',
              'experiments/dflash_extensions_20260916/modules.py', 'experiments/dflash_reconstruction_20260913/common.py',
              'experiments/dflash_transformers_20260912/upstream/dflash/model.py',
              'experiments/dflash_ready_20260913/setup/qwen4b.json', 'experiments/dflash_ready_20260913/setup_eagle_env.sh'}
    compat = REPO / 'experiments/dflash_ready_20260913/compat/EAGLE'
    files |= {str(p.relative_to(REPO)) for p in compat.rglob('*')
              if p.is_file() and 'figs' not in p.relative_to(compat).parts and '__pycache__' not in p.parts}
    files |= {f'experiments/dflash_auf32_20260912/setup/{d}_eval.json' for d in ('math', 'kicad', 'nanocoder')}
    files |= {f'rebuttal/runs/l1_lora_sweep_20261107/data/dev/{d}_dev.json' for d in ('math', 'kicad', 'nanocoder')}
    files |= {str(p.relative_to(REPO)) for p in HERE.glob('*.py')}
    (HERE / '.build').mkdir(exist_ok=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as tf:
        for rel in sorted(files):
            info = tf.gettarinfo(str(REPO / rel), arcname=rel)
            info.mtime = 0; info.uid = info.gid = 0; info.uname = info.gname = ''
            with open(REPO / rel, 'rb') as fh:
                tf.addfile(info, fh)
    out = HERE / '.build/code.tar'
    data = buf.getvalue()
    if not out.exists() or out.read_bytes() != data:
        out.write_bytes(data)
    return out


# ---------------------------------------------------------------- image (env_image = relayspec_modal.env_image, verbatim)
TORCH_INDEX = 'https://download.pytorch.org/whl/cu129'
env_image = (
    modal.Image.debian_slim(python_version='3.12')
    .apt_install('git', 'build-essential', 'curl', 'procps')
    .uv_pip_install('torch==2.13.0+cu129', 'torchvision==0.28.0+cu129', 'torchaudio==2.11.0+cu129',
                    'torchcodec==0.16.0+cu129', index_url=TORCH_INDEX, extra_options='--no-deps')
    .uv_pip_install(requirements=[str(HERE.parent / 'requirements_turing.txt')],
                    extra_index_url='https://flashinfer.ai/whl/cu129',
                    find_links='https://flashinfer.ai/whl/flashinfer-cubin/',
                    extra_options='--no-deps --index-strategy unsafe-best-match')
    .env({'HF_HOME': '/models/hf_home', 'TOKENIZERS_PARALLELISM': 'false', 'PYTHONUNBUFFERED': '1'})
)
eagle_image = (
    env_image
    .uv_pip_install(requirements=[str(HERE / 'eagle_overlay.txt')],
                    extra_options='--no-deps')
    .run_commands('python -c "import importlib.metadata as m; print({n: m.version(n) for n in '
                  '[\'transformers\',\'peft\',\'accelerate\',\'tokenizers\',\'huggingface-hub\',\'torch\',\'safetensors\']})"')
)
image = eagle_image.add_local_file(str(_code_tar()), CODE_TAR_REMOTE) if modal.is_local() else eagle_image


# ---------------------------------------------------------------- container side
def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _sh(c):
    try:
        return subprocess.run(['bash', '-lc', c], capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f'error: {e}'


def _host():
    return dict(gpu=_sh('nvidia-smi --query-gpu=name,driver_version,memory.total,pci.bus_id --format=csv,noheader'),
                cpu_model=_sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"), nproc=_sh('nproc'),
                hostname=_sh('hostname'), modal_task_id=os.environ.get('MODAL_TASK_ID'), python=sys.version.split()[0])


def _versions():
    import importlib.metadata as m
    return {n: m.version(n) for n in ('transformers', 'peft', 'accelerate', 'tokenizers', 'huggingface-hub', 'torch',
                                       'safetensors')}


def _prepare(aid, d, gatecheck):
    root = Path(REMOTE_ROOT)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    with tarfile.open(CODE_TAR_REMOTE) as tf:
        tf.extractall(root)
    sys.path.insert(0, str(root / L7_REL))
    import common_l7 as C
    checks = {}
    # model_staging: same relative names as node08 (target + math adapter from relayspec-models, EAGLE-3 from /x3)
    ms = root / 'model_staging'; ms.mkdir()
    (ms / 'dflash_qwen3_4b').symlink_to('/models/model_staging/dflash_qwen3_4b')
    (ms / 'qwen3_4b_math_lora_20260906').symlink_to('/models/model_staging/qwen3_4b_math_lora_20260906')
    (ms / 'eagle3_qwen3_4b').symlink_to('/x3/model_staging/eagle3_qwen3_4b')
    eagle = ms / 'eagle3_qwen3_4b'
    for f in ('config.json', 'model.safetensors'):
        assert _sha(eagle / f) == C.EAGLE_FILES[f], f
    checks['eagle_files'] = 'ok'
    # prompt files: warmup + gate ids from the volume, eval files from the tar; all nine pinned
    for name in os.listdir('/x3/inputs/setup'):
        shutil.copyfile(f'/x3/inputs/setup/{name}', C.SETUP / name)
    for name, want in C.SETUP_FILES.items():
        assert _sha(C.SETUP / name) == want, name
    checks['setup_files'] = 'ok'
    # target adapters
    if d in ADAPTER_DIRS:
        dest = root / ADAPTER_DIRS[d]; dest.parent.mkdir(parents=True, exist_ok=True); dest.symlink_to(f'/x3/adapters/{d}')
        for f, want in ADAPTER_SHA[d].items():
            assert _sha(dest / f) == want, (d, f)
        checks['adapter'] = ADAPTER_SHA[d]
    else:
        a = ms / 'qwen3_4b_math_lora_20260906/math_grpo'
        checks['adapter'] = {f: _sha(a / f) for f in ('adapter_config.json', 'adapter_model.safetensors')}
        rec = json.loads((a / 'modal_stage_receipt.json').read_text())
        assert all(v.startswith('ok') for k, v in rec['files'].items() if k.startswith('adapter_')), rec
    # the X3 package's own required-files list (package code, L7 code, L1 dev files)
    r = subprocess.run(['sha256sum', '--quiet', '-c', f'{PKG_REL}/required_files.sha256'], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    checks['required_files'] = 'ok'
    v = _versions()
    assert all(v[k] == want for k, want in C.EAGLE_VERSIONS.items()), v
    checks['versions'] = v
    # export
    pkg = root / PKG_REL
    if gatecheck:
        exp = pkg / 'fit' / aid / 'gate' / d / 'export'; exp.mkdir(parents=True)
        for f in ('model.safetensors', 'config.json'):
            shutil.copyfile(f'/x3/inputs/gate/{aid}/{d}/export/{f}', exp / f)
        got = _sha(exp / 'model.safetensors')
        assert got == TURING_GATE_EXPORT_SHA[aid], got
    else:
        want = json.loads((pkg / 'validation' / f'eval_{aid}_{d}_release.json').read_text())['export_sha256']
        meta = json.loads(Path(f'/x3/inputs/fc/{aid}__{d}.json').read_text())
        assert meta['ok'], meta
        tpl = Path('/x3/inputs/gate/maps_lr1e-3/math/export/model.safetensors').read_bytes()
        hdr = Path(f'/x3/inputs/fc/{aid}__{d}.hdr').read_bytes(); fc = Path(f'/x3/inputs/fc/{aid}__{d}.fc').read_bytes()
        o, n = meta['fc_offset'], meta['fc_nbytes']
        assert hdr == tpl[:meta['header_len']] and len(fc) == n
        exp = pkg / 'fit' / aid / 'runs' / d / 'export'; exp.mkdir(parents=True)
        (exp / 'model.safetensors').write_bytes(tpl[:o] + fc + tpl[o + n:])
        shutil.copyfile(eagle / 'config.json', exp / 'config.json')     # = x3_rebuild.py: copy the released config.json
        got = _sha(exp / 'model.safetensors')
        assert got == want, f'spliced export sha {got} != released {want}'
    checks['export_sha256'] = got
    return root, checks


def _tau(rows):
    return sum(r['accepted_new_tokens_upstream'] for r in rows) / sum(r['verification_steps'] for r in rows)


@app.function(image=image, gpu='L40S', cpu=4.0, memory=32768, timeout=5 * 3600,
              volumes={'/models': models_vol, '/x3': x3_vol})
def x3_cell(aid: str, d: str, gatecheck: bool = False, run: str = '', shard: int = -1):
    t0 = time.time()
    run = run or _run_name(aid, d, gatecheck, shard)
    dest = Path('/x3/results') / run; dest.mkdir(parents=True, exist_ok=True)
    meta = dict(aid=aid, d=d, gatecheck=gatecheck, shard=shard, run=run, host=_host(), code_tar_sha256=_sha(CODE_TAR_REMOTE),
                started_unix=t0)
    try:
        root, checks = _prepare(aid, d, gatecheck)
    except Exception as e:  # noqa: BLE001
        meta.update(error=f'prepare failed: {type(e).__name__}: {e}', seconds=round(time.time() - t0, 1))
        (dest / 'run_meta.json').write_text(json.dumps(meta, indent=1)); x3_vol.commit()
        return dict(meta=meta, measurement=None)
    meta['checks'] = checks
    out = root / PKG_REL / 'eval' / (aid + ('_gatecheck' if gatecheck else '')) / 'measurements' / f'{d}_eagle_part{max(shard, 0)}.json'
    env = {**os.environ, 'SLURM_JOB_ID': f"modal-{os.environ.get('MODAL_TASK_ID', 'unknown')}", 'OMP_NUM_THREADS': '4',
           'MKL_NUM_THREADS': '4', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
           'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    cmd = ['timeout', '--signal=TERM', str(TIMEOUT[d]), sys.executable, f'{PKG_REL}/x3_eval.py', '--arm', aid, '--domain', d]
    if shard >= 0:
        cmd = cmd[:4] + ['modal_setup/x3_dev/x3_eval_shard.py', '--shard', str(shard), '--shards', str(SHARDS)] + cmd[5:]
    if gatecheck:
        cmd.append('--gatecheck')
    meta.update(cmd=cmd, slurm_job_id=env['SLURM_JOB_ID'])
    stop = threading.Event()

    def sync():
        while not stop.wait(60):
            if out.is_file():
                try:
                    shutil.copyfile(out, dest / out.name); x3_vol.commit()
                except Exception:  # noqa: BLE001
                    pass
    th = threading.Thread(target=sync, daemon=True); th.start()
    t1 = time.time()
    with open(dest / 'log.txt', 'w') as log:
        proc = subprocess.Popen(cmd, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line); log.write(line)
        rc = proc.wait()
    stop.set()
    meta.update(returncode=rc, eval_seconds=round(time.time() - t1, 1), seconds=round(time.time() - t0, 1))
    m = None
    if out.is_file():
        shutil.copyfile(out, dest / out.name)
        m = json.loads(out.read_text())
        rows = m['rows']
        meta.update(rows=len(rows), complete=m['complete'], tau=_tau(rows) if rows else None,
                    export_sha256_in_measurement=m['export_sha256'])
    prov = list((root / PKG_REL / 'provenance').glob('*.json')) + list((root / L7_REL / 'provenance').glob('*.json'))
    for p in prov:
        shutil.copyfile(p, dest / p.name)
    (dest / 'run_meta.json').write_text(json.dumps(meta, indent=1)); x3_vol.commit()
    return dict(meta=meta, measurement=m)


@app.function(image=image, cpu=2.0, memory=4096, timeout=1800, volumes={'/x3': x3_vol})
def stage_eagle():
    from huggingface_hub import hf_hub_download
    with tarfile.open(CODE_TAR_REMOTE) as tf:
        tf.extractall('/tmp/code')
    sys.path.insert(0, f'/tmp/code/{L7_REL}')
    import common_l7 as C
    dest = Path('/x3/model_staging/eagle3_qwen3_4b'); dest.mkdir(parents=True, exist_ok=True)
    rows = {}
    for f, want in C.EAGLE_FILES.items():
        if not ((dest / f).is_file() and _sha(dest / f) == want):
            hf_hub_download(C.EAGLE_REPO, f, revision=C.EAGLE_REVISION, local_dir=str(dest))
        rows[f] = 'ok' if _sha(dest / f) == want else f'SHA MISMATCH {_sha(dest / f)}'
    shutil.rmtree(dest / '.cache', ignore_errors=True)
    (dest / 'modal_stage_receipt.json').write_text(json.dumps(dict(repo=C.EAGLE_REPO, revision=C.EAGLE_REVISION, files=rows), indent=1))
    x3_vol.commit()
    return rows


# ---------------------------------------------------------------- local entrypoints
RESULTS = HERE / 'results'


def _run_name(aid, d, gatecheck, shard=-1):
    return f"{aid}{'_gatecheck' if gatecheck else ''}__{d}" + (f'__s{shard}' if shard >= 0 else '')


def _released_cells():
    out = []
    for p in sorted((REPO / PKG_REL / 'validation').glob('eval_*_release.json')):
        r = json.loads(p.read_text())
        aid, d = p.name[len('eval_'):-len('_release.json')].rsplit('_', 1)
        fc = HERE / 'inputs/fc' / f'{aid}__{d}.json'
        if r.get('passed') and r.get('manual_audit') and fc.is_file() and json.loads(fc.read_text()).get('ok'):
            out.append((aid, d))
    return out


def _save(res):
    RESULTS.mkdir(exist_ok=True)
    meta, m = res['meta'], res['measurement']
    run = meta['run']
    (RESULTS / f'{run}.run_meta.json').write_text(json.dumps(meta, indent=1))
    if m is not None:
        (RESULTS / f'{run}.measurement.json').write_text(json.dumps(m, indent=2))
    print('DONE', run, 'rc', meta.get('returncode'), 'rows', meta.get('rows'), 'tau', meta.get('tau'),
          'err', meta.get('error'), flush=True)


@app.local_entrypoint()
def stage():
    print(json.dumps(stage_eagle.remote(), indent=1))


@app.local_entrypoint()
def launch(cells: str = '', gatecheck: str = '', redo: bool = False, sharded: bool = False, domains: str = ''):
    todo = []
    if gatecheck:
        todo += [(a, 'math', True) for a in gatecheck.split(',')]
    if cells == 'released':
        todo += [(a, d, False) for a, d in _released_cells()]
    elif cells:
        todo += [tuple(c.split(':')) + (False,) for c in cells.split(',')]
    if domains:
        todo = [c for c in todo if c[1] in domains.split(',')]
    todo = [c + (k,) for c in todo for k in (range(0, SHARDS, 2) if sharded else (-1,))]
    if not redo:
        todo = [c for c in todo if not (RESULTS / f"{_run_name(*c)}.measurement.json").is_file()]
    print('launching', len(todo), todo, flush=True)
    calls = [(c, x3_cell.spawn(c[0], c[1], gatecheck=c[2], shard=c[3])) for c in todo]
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(max(1, len(calls))) as ex:
        futs = {ex.submit(fc.get): c for c, fc in calls}
        for f in cf.as_completed(futs):
            try:
                _save(f.result())
            except Exception as e:  # noqa: BLE001
                print('FAILED', futs[f], type(e).__name__, e, flush=True)
