"""T1o E5-table extra timing passes 1 and 2 on Modal L40S (2026-11-09; user-approved "run the 2 extra passes on modal L40s").

Reviewer 1TGT W1 hybrid table: Qwen3-8B target <- Qwen3-4B DFlash drafter (T1), arms e10_mse25_lr1e-3, e5_hybrid_l0.1,
e5_hybrid_l1, e10_auf_lr1e-3, plus the native Qwen3-8B DFlash drafter, on the T1 confirmation cohorts (math, gsm, code,
chat; 128 prompts each, cap 2048, greedy) - exactly what Turing timing pass 0 ran. Evaluation only.

Separate Modal app `relayspec-t1opasses` (own billing filter) and own volume `relayspec-t1opasses` mounted at /t1op:
  /t1op/ckpt/runs/<cell>/export/{overrides.safetensors,export.json}  the 4 released exports (copied from node08 scratch;
                                                                      sha256 = validation/fit_<arm>_receipt.json)
  /t1op/results/<block>/<run>/                                       outputs (evaluation JSON, log, gate receipt, run_result)
Image = relayspec_modal.env_image definition (exact Turing pip freeze). Models from `relayspec-models` (read only).

One container (block) per (pass r in {1,2}, task): native + the 4 mapped arms of that task for pass r, each a separate
evaluator process (fresh model load, as on Turing), so x native is measured within one host. Order: pass 1 native first,
pass 2 native last (mapped order reversed). After each run the driver computes tau and per-prompt output identity against
the Turing pass-0 run of the same (arm, task). |tau diff| > TAU_TOL -> that run is marked tau_ok False (its throughput is
not reported); if NATIVE fails parity the block stops (no valid denominator).

  modal run --detach modal_setup/t1o_passes/t1op_modal.py::launch [--only p1_math,p2_chat]
  modal run modal_setup/t1o_passes/t1op_modal.py::upload_ckpt            (one-off; CPU)
"""
import hashlib, io, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] if modal.is_local() else Path('/')
APP_NAME = 'relayspec-t1opasses'
REMOTE_ROOT = '/tmp/yashas.kotre/spec_decode'
CODE_TAR_REMOTE = '/opt/relayspec/code.tar'
BUILD_DIR = HERE / '.build'
PKG = 'rebuttal/runs/t1_objectives_20261107'
ARMS = ('e10_mse25_lr1e-3', 'e5_hybrid_l0.1', 'e5_hybrid_l1', 'e10_auf_lr1e-3')
CELLS = {'e10_mse25_lr1e-3': 'T1_mse25_n8192_e3_lr0.001', 'e5_hybrid_l0.1': 'T1_e5_hybrid_l0.1_n8192_a32_e3_lr0.001',
         'e5_hybrid_l1': 'T1_e5_hybrid_l1_n8192_a32_e3_lr0.001', 'e10_auf_lr1e-3': 'T1_sweep_auf_n8192_a32_e3_lr0.001'}
TASKS = ('math', 'gsm', 'code', 'chat')
TAU_TOL = 0.005   # half a unit of the last printed digit (tables print tau to 2 decimals); exact match expected
RUN_TIMEOUT = 2 * 3600

app = modal.App(APP_NAME)
models_vol = modal.Volume.from_name('relayspec-models')
t1op_vol = modal.Volume.from_name('relayspec-t1opasses', create_if_missing=True)


def _code_tar() -> Path:
    """Local only: canonical code-bundle members + the T1o package + this folder's *.py and ref/*.json."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('bcb', REPO / 'rebuttal/runs/node_stage_20261106/build_code_bundle.py')
    bcb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bcb)
    files = set(bcb.members([PKG]))
    files |= {str(p.relative_to(REPO)) for p in HERE.glob('*.py')}
    files |= {str(p.relative_to(REPO)) for p in (HERE / 'ref').glob('*.json')}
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


# ---------------------------------------------------------------- image (same definition as relayspec_modal.env_image)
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
image = env_image.add_local_file(str(_code_tar()), CODE_TAR_REMOTE) if modal.is_local() else env_image


# ---------------------------------------------------------------- container side
def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _prepare():
    root = Path(REMOTE_ROOT)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    with tarfile.open(CODE_TAR_REMOTE) as tf:
        tf.extractall(root)
    (root / 'model_staging').symlink_to('/models/model_staging')
    for cell in CELLS.values():  # exports to the exact pass-0 path (container-local copy; contract hashes the file)
        dst = root / PKG / 'runs' / cell / 'export'
        dst.mkdir(parents=True, exist_ok=True)
        for f in ('overrides.safetensors', 'export.json'):
            shutil.copy2(f'/t1op/ckpt/runs/{cell}/export/{f}', dst / f)
    return root


def _host():
    def sh(c):
        try:
            return subprocess.run(['bash', '-lc', c], capture_output=True, text=True, timeout=60).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f'error: {e}'
    return dict(gpu=sh('nvidia-smi --query-gpu=name,driver_version,memory.total,pci.bus_id,clocks.max.sm --format=csv,noheader'),
                cpu_model=sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"), nproc=sh('nproc'),
                cpu_quota=sh('cat /sys/fs/cgroup/cpu.max 2>/dev/null'), hostname=sh('hostname'),
                modal_task_id=os.environ.get('MODAL_TASK_ID'), python=sys.version.split()[0])


def _metrics(rows):
    acc = [x for row in rows for x in row['acceptance_lengths']]
    return dict(mean_tps=sum(len(r['output_ids']) / r['seconds'] for r in rows) / len(rows),
                tau=sum(acc) / len(acc), output_tokens=sum(len(r['output_ids']) for r in rows),
                cap_hits=sum(r['finish_reason'] == 'length' for r in rows), n_rows=len(rows),
                gen_seconds=sum(r['seconds'] for r in rows))


def _out_sha(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]


@app.function(image=image, gpu='L40S', cpu=4.0, memory=32768, timeout=12 * 3600,
              volumes={'/models': models_vol, '/t1op': t1op_vol})
def run_block(block: dict):
    root = _prepare()
    task_id = os.environ.get('MODAL_TASK_ID')
    dest = Path('/t1op/results') / block['name']
    dest.mkdir(parents=True, exist_ok=True)
    ref = json.loads((root / 'modal_setup/t1o_passes/ref/ref_runs.json').read_text())
    meta = dict(block=block['name'], code_tar_sha256=_sha(CODE_TAR_REMOTE), host=_host(), started_unix=time.time(), runs=[])
    print('BLOCK', block['name'], json.dumps(meta['host']), flush=True)
    for arm, cell in CELLS.items():  # export identity = the fit receipt that pass 0 evaluated
        want = json.loads((root / PKG / f'validation/fit_{arm}_receipt.json').read_text())['export_sha256']
        got = _sha(root / PKG / 'runs' / cell / 'export/overrides.safetensors')
        if got != want:
            meta.update(stopped=True, stop_reason=f'export sha mismatch {arm}: {got} != {want}')
            (dest / f'block_meta_{task_id}.json').write_text(json.dumps(meta, indent=1) + '\n'); t1op_vol.commit()
            return meta
    meta['exports_verified'] = True
    for run in block['runs']:
        rdir = dest / run['run_id']
        prev = rdir / 'run_result.json'
        if prev.exists() and json.loads(prev.read_text()).get('complete'):
            meta['runs'].append(dict(run_id=run['run_id'], skipped='already complete (container restart)'))
            continue
        if rdir.exists():  # partial output from a preempted container: keep aside, rerun from scratch
            rdir.rename(dest / f"{run['run_id']}.incomplete_{int(time.time())}")
        out = Path('/tmp/t1op_out') / run['run_id']
        shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
        env = {**os.environ, 'SLURM_JOB_ID': f'modal-{task_id}', 'T1OP_OUT': str(out), 'T1OP_TAG': run['tag'],
               'T1OP_PASS': str(run['timing_pass']), 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
               'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
        cmd = ['timeout', '--signal=TERM', str(RUN_TIMEOUT), 'python', 'modal_setup/t1o_passes/t1op_eval.py',
               '--arm', run['arm'], '--task', run['task'], '--timing-pass', str(run['timing_pass'])]
        gpu_q = ('nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,power.draw,utilization.gpu,'
                 'clocks_throttle_reasons.active --format=csv,noheader')
        gpu_before = subprocess.run(['bash', '-lc', gpu_q], capture_output=True, text=True).stdout.strip()
        t0 = time.time()
        with open(out / 'log.txt', 'w') as log:
            log.write('CMD ' + json.dumps(cmd) + '\n'); log.flush()
            proc = subprocess.Popen(cmd, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                log.write(line)
                if not line.startswith('EVAL '):
                    sys.stdout.write(f"[{run['run_id']}] {line}")
            rc = proc.wait()
        wall = time.time() - t0
        jsons = list(out.glob('evaluations/*/part0.json'))
        res = dict(run_id=run['run_id'], tag=run['tag'], arm=run['arm'], task=run['task'], timing_pass=run['timing_pass'],
                   returncode=rc, wall_seconds=round(wall, 1), started_unix=t0, gpu_state_before=gpu_before,
                   gpu_state_after=subprocess.run(['bash', '-lc', gpu_q], capture_output=True, text=True).stdout.strip(),
                   outputs=[str(p.relative_to(out)) for p in jsons], complete=False)
        if rc == 0 and len(jsons) == 1:
            j = json.loads(jsons[0].read_text())
            if j.get('complete') and len(j['rows']) == 128:
                m = _metrics(j['rows'])
                r0 = ref[run['tag']]['0']
                same = sum(r0['out_sha'].get(x['id']) == _out_sha(x['output_ids']) for x in j['rows'])
                res.update(complete=True, key=j['key'], gpu_name=j.get('gpu_name'), job_id=j.get('job_id'), **m,
                           turing_p0_tau=r0['tau'], tau_diff=m['tau'] - r0['tau'], tau_ok=abs(m['tau'] - r0['tau']) <= TAU_TOL,
                           tau_exact=m['tau'] == r0['tau'], outputs_identical_to_turing_p0=same,
                           turing_p0_mean_tps=r0['mean_tps'])
        (out / 'run_result.json').write_text(json.dumps(res, indent=1) + '\n')
        shutil.copytree(out, rdir)
        meta['runs'].append({k: v for k, v in res.items() if k != 'outputs'})
        (dest / f'block_meta_{task_id}.json').write_text(json.dumps(meta, indent=1) + '\n')
        t1op_vol.commit()
        print('RUN', json.dumps({k: res.get(k) for k in ('run_id', 'returncode', 'complete', 'mean_tps', 'tau', 'turing_p0_tau',
                                                        'tau_ok', 'outputs_identical_to_turing_p0', 'wall_seconds')}), flush=True)
        if run['arm'] == 'native' and not (res['complete'] and res['tau_ok']):
            meta.update(stopped=True, stop_reason=f"native run {run['run_id']} failed or failed tau parity")
            break
    meta['finished_unix'] = time.time()
    (dest / f'block_meta_{task_id}.json').write_text(json.dumps(meta, indent=1) + '\n')
    t1op_vol.commit()
    return meta


def make_blocks():
    blocks = []
    for r in (1, 2):
        for t in TASKS:
            order = ['native', *ARMS] if r == 1 else [*reversed(ARMS), 'native']
            blocks.append(dict(name=f'p{r}_{t}', runs=[dict(run_id=f'{a}_{t}_p{r}', tag=f'{a}|{t}', arm=a, task=t, timing_pass=r)
                                                        for a in order]))
    return blocks


@app.function(image=env_image, cpu=2.0, timeout=3600, volumes={'/t1op': t1op_vol})
def verify_ckpt(expected: dict):
    got = {}
    for rel, want in expected.items():
        got[rel] = _sha(f'/t1op/ckpt/{rel}')
    return {rel: dict(want=expected[rel], got=got[rel], ok=got[rel] == expected[rel]) for rel in expected}


@app.local_entrypoint()
def check_ckpt():
    pkg = REPO / PKG
    expected = {f'runs/{c}/export/overrides.safetensors': json.loads((pkg / f'validation/fit_{a}_receipt.json').read_text())['export_sha256']
                for a, c in CELLS.items()}
    print(json.dumps(verify_ckpt.remote(expected), indent=1))


@app.local_entrypoint()
def launch(only: str = ''):
    blocks = make_blocks()
    if only:
        names = set(only.split(','))
        blocks = [b for b in blocks if b['name'] in names]
    print('launching', len(blocks), 'blocks:', [b['name'] for b in blocks], flush=True)
    for res in run_block.map(blocks, order_outputs=False, return_exceptions=True):
        if isinstance(res, Exception):
            print('BLOCK_EXCEPTION', repr(res), flush=True)
        else:
            print('BLOCK_DONE', json.dumps({k: res.get(k) for k in ('block', 'stopped', 'stop_reason')}),
                  json.dumps([{k: r.get(k) for k in ('run_id', 'complete', 'mean_tps', 'tau', 'tau_ok')} for r in res['runs']]), flush=True)
