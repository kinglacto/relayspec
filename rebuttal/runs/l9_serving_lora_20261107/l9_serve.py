#!/usr/bin/env python3
"""One L9 serving cell = the paper's run.sh for one (mode, tag, clients) job, with outputs in this package.

  l9_serve.py --arm {native,mapped,body,body_r16,pooled_body,pooled_maps} --tag {gate,full} --clients N
              --bankset {dry,main} [--requests {full384,kicad_gate}] [--permuted]

What runs (all paper code UNCHANGED, sha256-pinned in common_l9.PAPER_FILES, executed through paper_exec with the
paper's directory variable R rebound to this cell's folder):
  * experiments/dflash_peak_deployment_20260912/server.py   (canonical AsyncLLM + LoRARequest, vLLM 0.28.0, BF16,
    FLASH_ATTN, compilation mode 3 + CUDA graphs, async scheduling = engine default, prefix caching on, 15 DFlash
    proposals, target LoRAs pinned, max_num_seqs = 32 as in the paper's client sweep)
  * experiments/dflash_peak_deployment_20260912/benchmark.py (closed-loop loopback HTTP streaming clients; warmup;
    prefix-cache reset before timing; bounded warmup/retry until a timed pass has zero JIT events; gate = kernel check
    + 8/16/32 gate requests, full = the 384-request workload)
  * the runtime installed by sitecustomize: lora_draft_sharing + batch_runtime (paper; per-request merged five-map bank
    via fusion_kernel.fused_bank in mode 'mapped'), plus, for mode 'body' only, l9_body_runtime (per-request drafter
    LoRA on vLLM Punica kernels; README section 3).
Environment = the paper's run.sh (client-sweep version) with: SD_TRIAL = l9_<bankset>, SD_PORT = 20000 + job % 10000
(free-port probe), caches in this package's node folder, SD_WARMUP_ALL_PREFILLS / SD_STOP_ON_COLD / SD_VERIFIER_AUDIT
unset (asserted). Modes 'pooled_*' run the paper's 'pooled' mode (one exported drafter for every request) on a merged
L1/paper export: the merged-weights reference of the KiCad equivalence gate (README G3).

Amendments (2026-11-08, README section 11):
  A1  body cells get their own vLLM compile-cache root, keyed by sha256(l9_body_runtime.py, body bank): vLLM's AOT key
      does not cover the runtime's monkeypatches, and the 2026-11-07 G3b body cells loaded a drafter graph compiled
      without them by the dry mapped cell (log: "Compiling model again due to a load failure ... 'l9_body_runtime'",
      then "Directly load AOT compilation" in every main body cell). Body cells also get $SD_L9_ORACLE (merged-export
      sources per bank slot, permutation-aware) for l9_oracle.py. G3b re-runs write runs/l9_main_a1/ (C.trial).
  A2  gate cells record per-request engine steps in the API server process (install_request_recorder; published in
      the paper's /stats counts as 'l9_requests'); full cells are unchanged.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_l9 as C  # noqa: E402

ARMS = dict(C.all_arms(True), pooled_body=dict(mode='pooled'), pooled_maps=dict(mode='pooled'))
FORBIDDEN_ENV = ['SD_WARMUP_ALL_PREFILLS', 'SD_STOP_ON_COLD', 'SD_VERIFIER_AUDIT', 'SD_POOLED_EXPORT', 'SD_BODY_BANK',
                 'SD_L9_ORACLE', 'SD_L9_REQUEST_RECORDER']
PERMUTATION = [1, 2, 0]      # negative control: bank slot k holds the adapter of slot PERMUTATION[k]
KICAD_GATE = 'requests_kicad_gate_l9.json'


def flag_for(a):
    if a.bankset == 'dry':
        return 'preflight_authorized'
    if a.arm == 'body_r16':
        return 'o1_body_r16_authorized'
    if a.arm == 'native' and a.clients == 1:
        return 'o2_native_c1_authorized'
    return 'full_authorized' if a.tag == 'full' else 'gate_authorized'


def bank_paths(a):
    banks = C.bankset_dir(a.bankset)
    rel = C.require_release(f'bind_{a.bankset}_release.json')
    out = {'SD_BATCH_BANK': banks / 'triple_bank.pt'}
    rank = ARMS[a.arm].get('rank')
    if rank:
        out['SD_BODY_BANK'] = banks / f'body_bank_r{rank}.pt'
    for key, p in out.items():
        if C.sha(p) != rel['files'][p.name]:
            raise RuntimeError(f'{p} differs from the audited bind release')
    if a.arm.startswith('pooled_'):
        arm = 'body' if a.arm == 'pooled_body' else 'mapped'
        row = C.read(banks / 'bind_receipt.json')['arms'][arm]['kicad']
        export = C.ROOT / row['export_dir']
        if C.sha(export / 'model.safetensors') != row['export_sha256']:
            raise RuntimeError('KiCad export changed after bind')
        out['SD_POOLED_EXPORT'] = export
    return out


def free_port(job):
    port = 20000 + job % 10000
    for _ in range(50):
        with socket.socket() as s:
            try:
                s.bind(('127.0.0.1', port))
                return port
            except OSError:
                port += 1
    raise RuntimeError('No free loopback port')


def prepare_cell(a, cell):
    for sub in ('setup', 'validation', 'measurements'):
        (cell / sub).mkdir(parents=True, exist_ok=True)
    for rel, want in C.SETUP_FILES.items():
        src = HERE / 'data/paper_setup' / rel
        if C.sha(src) != want:
            raise RuntimeError(f'paper setup copy changed: {rel}')
        (cell / 'setup' / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, cell / 'setup' / rel)
    if a.requests == 'kicad_gate':
        data = C.read(HERE / 'data/paper_setup/requests_oracle_trial0.json')
        kicad = dict(gate=[r for r in data['gate'] if r['domain'] == 1], full=[r for r in data['full'] if r['domain'] == 1])
        assert len(kicad['gate']) == 3 and len(kicad['full']) == 128
        (cell / 'setup' / KICAD_GATE).write_text(json.dumps(kicad, indent=2))
        return KICAD_GATE
    return 'requests_oracle_trial0.json'


def permute(path, cell, kind):
    """Diagnostic negative control: the same tensors with the target order rotated (math<-kicad<-nanocoder), labels kept."""
    import torch
    bank = torch.load(path, weights_only=True, map_location='cpu')
    order = PERMUTATION
    if kind == 'mapped':
        bank['weights'] = bank['weights'][order].contiguous()
    else:
        for layer in bank['layers'].values():
            for proj in layer.values():
                proj['A'] = proj['A'][order].contiguous()
                proj['B'] = proj['B'][order].contiguous()
    out = cell / 'setup' / (path.stem + '_permuted.pt')
    torch.save(bank, out)
    return out


def oracle_sources(a, cell):
    """A1: merged-weight source of the adapter in each body-bank slot (the evaluated export, or the dry asset holding
    the 35 merged projections), rotated like the bank for the permuted control; sha256-checked here."""
    receipt = C.read(C.bankset_dir(a.bankset) / 'bind_receipt.json')['arms']['body']
    order = PERMUTATION if a.permuted else [0, 1, 2]
    slots = []
    for k in range(3):
        d = C.DOMAINS[order[k]]
        row = receipt[d]
        if row.get('export_dir'):
            path, want = C.ROOT / row['export_dir'] / 'model.safetensors', row['export_sha256']
        else:
            path, want = Path(row['source']['asset']), row['asset_sha256']
        if C.sha(path) != want:
            raise RuntimeError(f'oracle source for {d} differs from the bind receipt: {path}')
        slots.append(dict(slot=k, domain=d, path=str(path), sha256=want))
    out = cell / 'setup' / 'l9_oracle_sources.json'
    C.write(out, dict(bankset=a.bankset, permuted=bool(a.permuted), slots=slots))
    return out


def body_cache_key(bank):
    """A1: compile-cache namespace of a body cell = runtime source + resident bank (no reuse across them)."""
    return hashlib.sha256(f"{C.sha(HERE / 'l9_body_runtime.py')}:{C.sha(bank)}".encode()).hexdigest()[:16]


def environment(a, cell, request_file, banks, job, cache=None):
    mode = ARMS[a.arm]['mode']
    runtime = HERE / 'runtime_body' if mode == 'body' else C.PEAK / 'setup/runtime'
    path = [runtime, C.PEAK] + ([HERE] if mode == 'body' else []) + [C.PILOT / 'setup/safe_draft_runtime', C.PILOT]
    cache = Path(cache) if cache else HERE / 'cache'
    env = dict(os.environ)
    for k in FORBIDDEN_ENV:
        env.pop(k, None)
    env.update({k: str(v) for k, v in banks.items()})
    env.update(SD_ROUTE_MODE='oracle', SD_BATCH_MODE=mode, SD_PORT=str(free_port(job)),
               SD_TRIAL=C.trial(a.bankset, a.tag, getattr(a, 'profile', 'paper')),
               SD_CONCURRENCY=str(a.clients), SD_MAX_NUM_SEQS=str(C.MAX_NUM_SEQS), SD_REQUEST_FILE=request_file,
               PYTHONPATH=':'.join(map(str, path)), SD_PERFORMANCE_PROFILE='optimized', VLLM_BATCH_INVARIANT='0',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', VLLM_USE_V2_MODEL_RUNNER='0', VLLM_WORKER_MULTIPROC_METHOD='spawn',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', SD_WARMUP_MAX_ATTEMPTS='3',
               VLLM_CACHE_ROOT=str(cache / ('vllm' if mode != 'body' else f"vllm_body_{body_cache_key(banks['SD_BODY_BANK'])}")),
               TORCHINDUCTOR_CACHE_DIR=str(cache / 'inductor'),
               TRITON_CACHE_DIR=str(cache / 'triton'), NUMBA_CACHE_DIR=str(cache / 'numba'), PYTHONDONTWRITEBYTECODE='1')
    if a.tag == 'gate':
        env['SD_L9_REQUEST_RECORDER'] = '1'      # A2: per-request engine-step records (gate cells only)
    for d in ('inductor', 'triton', 'numba'):
        (cache / d).mkdir(parents=True, exist_ok=True)
    Path(env['VLLM_CACHE_ROOT']).mkdir(parents=True, exist_ok=True)
    return env


def snapshot(env, cell):
    import vllm
    root = Path(vllm.__file__).resolve().parent
    return dict(versions={n: importlib.metadata.version(n) for n in ['vllm', 'torch', 'transformers', 'numpy', 'triton', 'fastapi', 'uvicorn', 'aiohttp']},
                vllm_source_sha256={n: C.sha(root / n) for n in C.VLLM_SOURCES},
                paper_files={p: C.sha(C.ROOT / p) for p in C.PAPER_FILES},
                package_files={p.name: C.sha(p) for p in sorted(HERE.glob('*.py'))} | {'runtime_body/sitecustomize.py': C.sha(HERE / 'runtime_body/sitecustomize.py')},
                banks={k: dict(path=env[k], sha256=C.sha(env[k])) for k in ('SD_BATCH_BANK', 'SD_BODY_BANK') if k in env},
                pooled_export=env.get('SD_POOLED_EXPORT'), env={k: env[k] for k in sorted(env) if k.startswith(('SD_', 'VLLM_', 'PYTHONPATH'))},
                job_id=os.environ.get('SLURM_JOB_ID'), node=socket.gethostname(), python=sys.executable,
                gpu=subprocess.run(['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total', '--format=csv,noheader'],
                                   capture_output=True, text=True).stdout.strip())


def install_request_recorder():
    """A2 (gate cells): per-request engine-step records in the API server process (vLLM's OutputProcessor sees one
    EngineCoreOutput per request per engine step, before any streaming coalescence). For each finished request:
    adapter (LoRA name), output token count, sha256 of the output token ids (C.ids_digest; joins the record to the
    benchmark row), the first 8 ids, and the number of new tokens of every engine step. With speculative decoding a
    decode step emits accepted + 1 tokens, so per-request tau = tokens after the first step / steps after the first.
    Published through the paper's /stats 'counts' block (CounterLogger.totals['l9_requests']); the client, the engine
    and the GPU path are unchanged."""
    import counters
    from vllm.v1.engine.output_processor import OutputProcessor
    records = counters.CounterLogger.totals.setdefault('l9_requests', [])
    live = {}
    original = OutputProcessor.process_outputs

    def process_outputs(self, engine_core_outputs, *args, **kwargs):
        for o in engine_core_outputs:
            st = self.request_states.get(o.request_id)
            if st is None:
                continue
            rec = live.setdefault(o.request_id, dict(lora=getattr(st, 'lora_name', None), steps=[], ids=[]))
            if o.new_token_ids:
                rec['steps'].append(len(o.new_token_ids))
                rec['ids'].extend(int(t) for t in o.new_token_ids)
            if o.finish_reason is not None:
                live.pop(o.request_id, None)
                records.append(dict(lora=rec['lora'], tokens=len(rec['ids']), ids_sha256=C.ids_digest(rec['ids']),
                                    head=rec['ids'][:8], steps=rec['steps'], finish=str(o.finish_reason)))
        return original(self, engine_core_outputs, *args, **kwargs)
    OutputProcessor.process_outputs = process_outputs
    return records


F2_COMPILATION = {'mode': 0, 'cudagraph_mode': 'FULL', 'cudagraph_capture_sizes': [1, 2, 4, 8, 16, 32, 64, 128, 192, 256, 384, 512]}


def run_server(cell, profile='paper'):
    """profile 'paper' = server.py unchanged. profile 'f2' (pre-registered fallback, README 2.6, flag
    f2_profile_fallback_authorized) = the same server with AsyncEngineArgs rebound so that compilation_config is the
    body-mixture study's validated profile (mode 0, FULL CUDA graphs) -- applied to EVERY arm of the fallback run."""
    import paper_exec
    rebind = {'R': cell}
    if os.environ.get('SD_L9_REQUEST_RECORDER') == '1':
        install_request_recorder()
    if profile == 'f2':
        from vllm.engine.arg_utils import AsyncEngineArgs

        def f2_args(**kw):
            assert kw['compilation_config'] == {'mode': 3}
            return AsyncEngineArgs(**dict(kw, compilation_config=dict(F2_COMPILATION)))
        rebind['AsyncEngineArgs'] = f2_args
    paper_exec.run_module(C.PEAK / 'server.py', rebind, after=('R', 'ROOT'), name='__main__')


def run_cell(a):
    C.verify_pins()
    C.guard(flag_for(a))
    if a.profile == 'f2':
        C.guard('f2_profile_fallback_authorized')
    if a.arm.startswith('pooled_') or a.permuted or a.requests != 'full384':
        assert a.tag == 'gate', 'equivalence / permutation diagnostics are gate-only'
    if a.permuted:
        assert a.arm in ('body', 'mapped')
    job = int(os.environ['SLURM_JOB_ID'])
    variant = ('kicad' if a.requests == 'kicad_gate' else 'full384') if not a.permuted else 'permuted'
    trial = C.trial(a.bankset, a.tag, a.profile)
    cell = C.cell_dir(trial, a.arm, a.tag, a.clients, 'full384' if variant == 'full384' else variant)
    measurement = cell / 'measurements' / f"{trial}_{a.tag}_oracle_{ARMS[a.arm]['mode']}_c{a.clients}.json"
    if measurement.exists():
        print('CELL_ALREADY_COMPLETE', measurement)
        return
    request_file = prepare_cell(a, cell)
    banks = bank_paths(a)
    if a.permuted:
        key = 'SD_BATCH_BANK' if a.arm == 'mapped' else 'SD_BODY_BANK'
        banks[key] = permute(banks[key], cell, a.arm)
    env = environment(a, cell, request_file, banks, job)
    if ARMS[a.arm]['mode'] == 'body':
        env['SD_L9_ORACLE'] = str(oracle_sources(a, cell))      # A1 merged-export oracle sources
    receipt = dict(arm=a.arm, mode=ARMS[a.arm]['mode'], tag=a.tag, clients=a.clients, bankset=a.bankset, requests=a.requests,
                   permuted=a.permuted, profile=a.profile, started=time.time())
    for k in FORBIDDEN_ENV:
        os.environ.pop(k, None)
    os.environ.update(env)   # benchmark.py (in this process) reads SD_* from os.environ, as under run.sh
    receipt['runtime'] = snapshot(env, cell)
    log = (cell / 'setup' / f'server_{job}.log').open('w')
    server = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--role', 'server', '--cell', str(cell), '--profile', a.profile],
                              env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        import paper_exec
        paper_exec.run_module(C.PEAK / 'benchmark.py', {'R': cell}, after=('R',), name='__main__',
                              argv=['--tag', a.tag, '--concurrency', str(a.clients)])
        receipt['benchmark_exit'] = 'ok'
    finally:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
        log.close()
        receipt['seconds'] = time.time() - receipt.pop('started')
        receipt['measurement'] = str(measurement.relative_to(HERE)) if measurement.exists() else None
        receipt['measurement_sha256'] = C.sha(measurement) if measurement.exists() else None
        C.write(cell / f'cell_receipt_{job}.json', receipt)
    print('L9_CELL_DONE', a.arm, a.tag, a.clients, a.bankset, measurement.exists(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--role', choices=['cell', 'server'], default='cell')
    ap.add_argument('--cell')
    ap.add_argument('--arm', choices=list(ARMS))
    ap.add_argument('--tag', choices=['gate', 'full'])
    ap.add_argument('--clients', type=int, choices=C.CLIENTS)
    ap.add_argument('--bankset', choices=['dry', 'main'])
    ap.add_argument('--requests', choices=['full384', 'kicad_gate'], default='full384')
    ap.add_argument('--permuted', action='store_true')
    ap.add_argument('--profile', choices=['paper', 'f2'], default='paper')
    a = ap.parse_args()
    if a.role == 'server':
        run_server(Path(a.cell), a.profile)
        return
    for k in ('arm', 'tag', 'clients', 'bankset'):
        if getattr(a, k) is None:
            raise SystemExit(f'--{k} is required')
    run_cell(a)


if __name__ == '__main__':
    main()
