"""E2a fresh-prompt cells, 3 timing passes each, mapped AND native, on Modal L40S (2026-11-09).

Separate Modal app `relayspec-e2a3pass` (its own billing filter) and its own volume `relayspec-e2a3pass`
(/e2a3: ckpt/ = the 8 paper checkpoints copied from Turing and sha256-verified; results/<block>/<run>/ = outputs).
The image definition is identical to modal_setup/relayspec_modal.py's env_image (exact Turing pip freeze).
Model weights come from the existing `relayspec-models` volume (read only here; never committed).

One container (block) per cell x campaign pass r in {0,1,2}: it runs the native drafter and every mapped checkpoint of
that cell for pass r, each as a separate evaluator process (fresh model load, as on Turing), so each pass's
mapped/native ratio is measured on one host. Run order inside a block: native first for passes 0 and 2, mapped first for pass 1 (coordinator directive).
After each run the driver computes tau and compares it with the Turing E2a tau of the same run tag; if
|tau_modal - tau_turing| > 0.02 the block stops (no further runs) and records the stop.

  modal run --detach modal_setup/e2a_3pass/e2a3_modal.py::launch [--only name1,name2]
"""
import hashlib, io, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] if modal.is_local() else Path('/')
APP_NAME = 'relayspec-e2a3pass'
REMOTE_ROOT = '/tmp/yashas.kotre/spec_decode'
CODE_TAR_REMOTE = '/opt/relayspec/code.tar'
BUILD_DIR = HERE / '.build'
PKG = 'rebuttal/runs/e2a_fresh_transfer_20261106'
TAU_TOL = 0.02

app = modal.App(APP_NAME)
models_vol = modal.Volume.from_name('relayspec-models')
e2a3_vol = modal.Volume.from_name('relayspec-e2a3pass', create_if_missing=True)


def _code_tar() -> Path:
    """Local only: canonical code-bundle members + the E2a package + this folder's *.py and ref/*.json."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('bcb', REPO / 'rebuttal/runs/node_stage_20261106/build_code_bundle.py')
    bcb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bcb)
    files = set(bcb.members([PKG]))
    files |= {str(p.relative_to(REPO)) for p in HERE.glob('*.py')}
    files |= {str(p.relative_to(REPO)) for p in (HERE / 'ref').glob('*.json')}
    files.add(str((HERE / 'blocks.json').relative_to(REPO)))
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
    bk = Path('/home/yashas.kotre/rebuttal_backup_20261006')
    bk.parent.mkdir(parents=True, exist_ok=True)
    if not bk.exists():
        bk.symlink_to('/e2a3/ckpt/rebuttal_backup_20261006')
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
                stopped=sum(r['finish_reason'] == 'stop' for r in rows), n_rows=len(rows),
                gen_seconds=sum(r['seconds'] for r in rows))


@app.function(image=image, gpu='L40S', cpu=4.0, memory=32768, timeout=4 * 3600,
              volumes={'/models': models_vol, '/e2a3': e2a3_vol})
def run_block(block: dict):
    root = _prepare()
    task = os.environ.get('MODAL_TASK_ID')
    dest = Path('/e2a3') / block.get('results_root', 'results') / block['name']
    dest.mkdir(parents=True, exist_ok=True)
    code_sha = _sha(CODE_TAR_REMOTE)
    ref = json.loads((root / 'modal_setup/e2a_3pass/ref/ref_runs.json').read_text())
    meta = dict(block=block['name'], code_tar_sha256=code_sha, host=_host(), started_unix=time.time(), runs=[])
    print('BLOCK', block['name'], json.dumps(meta['host']), flush=True)
    # checkpoint identity (paper hashes, checkpoint_sha256.txt)
    want = {l.split()[1]: l.split()[0] for l in (root / PKG / 'checkpoint_sha256.txt').read_text().splitlines() if l.strip()}
    for run in block['runs']:
        if run.get('checkpoint'):
            got = _sha(run['checkpoint'])
            if got != want[run['checkpoint']]:
                meta.update(stopped=True, stop_reason=f"checkpoint sha mismatch {run['checkpoint']}: {got}")
                (dest / f'block_meta_{task}.json').write_text(json.dumps(meta, indent=1) + '\n'); e2a3_vol.commit()
                return meta
    meta['checkpoints_verified'] = True
    for run in block['runs']:
        rdir = dest / run['run_id']
        prev = rdir / 'run_result.json'
        if prev.exists() and json.loads(prev.read_text()).get('complete'):
            meta['runs'].append(dict(run_id=run['run_id'], skipped='already complete (container restart)'))
            continue
        if rdir.exists():  # partial output from a preempted container: keep aside, rerun from scratch
            rdir.rename(dest / f"{run['run_id']}.incomplete_{int(time.time())}")
        out = Path('/tmp/e2a3_out') / run['run_id']
        shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
        env = {**os.environ, 'SLURM_JOB_ID': f'modal-{task}', 'E2A3_OUT': str(out), 'E2A3_TAG': run['tag'],
               'E2A3_PASS': str(run['harness_pass']), 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
               'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
        cmd = ['timeout', '--signal=TERM', str(run['timeout_s']), 'python', *run['args']]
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
        mev = root / PKG / 'matched/evaluations'
        if mev.exists():
            shutil.move(str(mev), str(out / 'matched_evaluations'))
        jsons = [p for p in list(out.glob('evaluations/*/part0.json')) + list(out.glob('matched_evaluations/*/*.json'))]
        res = dict(run_id=run['run_id'], tag=run['tag'], campaign_pass=run['campaign_pass'], harness_pass=run['harness_pass'],
                   returncode=rc, wall_seconds=round(wall, 1), started_unix=t0, gpu_state_before=gpu_before,
                   gpu_state_after=subprocess.run(['bash', '-lc', gpu_q], capture_output=True, text=True).stdout.strip(), outputs=[str(p.relative_to(out)) for p in jsons], complete=False)
        if rc == 0 and len(jsons) == 1:
            j = json.loads(jsons[0].read_text())
            if j.get('complete') and len(j['rows']) == 128:
                m = _metrics(j['rows'])
                ref_tau = ref[run['tag']]['0']['tau']
                res.update(complete=True, key=j['key'], gpu_name=j.get('gpu_name'), job_id=j.get('job_id'), **m,
                           turing_tau=ref_tau, tau_diff=m['tau'] - ref_tau, tau_ok=abs(m['tau'] - ref_tau) <= TAU_TOL)
        (out / 'run_result.json').write_text(json.dumps(res, indent=1) + '\n')
        shutil.copytree(out, rdir)
        meta['runs'].append({k: v for k, v in res.items() if k != 'outputs'})
        (dest / f'block_meta_{task}.json').write_text(json.dumps(meta, indent=1) + '\n')
        e2a3_vol.commit()
        print('RUN', json.dumps({k: res.get(k) for k in ('run_id', 'returncode', 'complete', 'mean_tps', 'tau', 'turing_tau', 'tau_ok', 'wall_seconds')}), flush=True)
        if not res['complete']:
            meta.update(stopped=True, stop_reason=f"run {run['run_id']} failed (rc {rc})")
            break
        if not res['tau_ok']:
            meta.update(stopped=True, stop_reason=f"tau parity: {run['run_id']} tau {res['tau']:.4f} vs Turing {res['turing_tau']:.4f}")
            break
    meta['finished_unix'] = time.time()
    (dest / f'block_meta_{task}.json').write_text(json.dumps(meta, indent=1) + '\n')
    e2a3_vol.commit()
    return meta


@app.local_entrypoint()
def launch(only: str = ''):
    blocks = json.loads((HERE / 'blocks.json').read_text())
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
