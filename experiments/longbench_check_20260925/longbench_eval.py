#!/usr/bin/env python3
"""LongBench input-length check: native Qwen3-4B DFlash drafter vs AR on the base Qwen3-4B target.

Generation/timing are those of experiments/dgx_spark_20260924/spark_eval.py (itself a port of the
canonical experiments/paper_expansion_20260919/evaluate.py): pinned upstream dflash_generate from
experiments/dflash_transformers_20260912/upstream, BF16, SDPA, greedy (temperature 0, top-p 1,
top-k 0), seed 0 reset per call, block size 16 (AR: block size 1 through the same function),
two 64-token warmups excluded, CUDA-synchronized timer around the generate call only (prompt
tensor built before, CPU conversion after). Changes: base target (no adapter), LongBench prompts
with stored prompt_token_ids (re-rendered and asserted equal at run time), 512-token cap,
natural EOS, per-prompt resume, Slurm guard + execution_policy.json + per-contract release
(identical key for preflight and full run), outputs in this folder.

  longbench_eval.py --method {native,ar} [--preflight]
Preflight: 4 prompts (shortest, bucket-2 and bucket-3 medians, longest) with caps 16/64/64/512.
"""
import argparse, hashlib, importlib.metadata, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = ROOT / 'experiments/dflash_transformers_20260912/upstream'
TARGET, DRAFT = 'model_staging/dflash_qwen3_4b/target', 'model_staging/dflash_qwen3_4b/draft'
EVAL, WARM = HERE / 'data/longbench_buckets.json', HERE / 'data/warmup.json'
CAP = 512


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''): h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp'); tmp.write_text(json.dumps(v)); tmp.replace(p)


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


def guard(preflight):
    policy = read(HERE / 'execution_policy.json')
    key = 'evaluation_preflight_authorized' if preflight else 'evaluation_authorized'
    if not policy.get(key, False): raise RuntimeError(f'{key} is false; not released')
    if not os.environ.get('SLURM_JOB_ID'): raise RuntimeError('GPU work requires a recorded Slurm allocation')


def assets(method):
    dirs = [ROOT / TARGET] + ([ROOT / DRAFT] if method == 'native' else [])
    return {str(p.relative_to(ROOT)): sha(p) for d in dirs for p in sorted(d.iterdir())
            if p.is_file() and p.suffix in {'.safetensors', '.json', '.txt', '.jinja', '.py'}}


def preflight_rows(rows):
    by = lambda b: sorted((r for r in rows if r['bucket'] == b), key=lambda r: r['prompt_tokens'])
    allr = sorted(rows, key=lambda r: r['prompt_tokens'])
    b2, b3 = by('b4k_8k'), by('b8k_16k')
    return [allr[0], b2[len(b2) // 2], b3[len(b3) // 2], allr[-1]], [16, 64, 64, CAP]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['native', 'ar'])
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--timing-pass', type=int, choices=[0], default=0)
    a = ap.parse_args()
    guard(a.preflight)
    rows, warm = read(EVAL), read(WARM)
    assert len(rows) == 96 and len(warm) == 2
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(UPSTREAM))
    from dflash.model import DFlashDraftModel, dflash_generate
    from dflash.benchmark import stop_token_ids
    contract = dict(experiment='longbench_check_20260925', method=a.method, timing_pass=a.timing_pass, cap=CAP,
                    temperature=0, top_p=1, top_k=0, seed=0, precision='bfloat16', attention='sdpa', engine='transformers',
                    block_size=1 if a.method == 'ar' else 16, target=TARGET, draft=DRAFT if a.method == 'native' else None,
                    timer='cuda-synchronized dflash_generate only; prompt tensor built before, CPU conversion after',
                    eval_sha=sha(EVAL), warmup_sha=sha(WARM), code_sha=sha(__file__),
                    upstream_sha=sha(UPSTREAM / 'dflash/model.py'), artifact_sha256=assets(a.method),
                    versions={n: importlib.metadata.version(n) for n in ['torch', 'transformers', 'safetensors']})
    key = digest(contract)
    if not a.preflight:
        rel = read(HERE / 'validation' / f'eval_{key}_release.json')
        if not (rel.get('passed') and rel.get('manual_audit') and rel.get('contract') == key):
            raise RuntimeError('Missing or stale audited release for ' + key)
    caps = None
    if a.preflight: rows, caps = preflight_rows(rows)
    dest = HERE / ('preflight_eval' if a.preflight else 'evaluations') / key / 'part0.json'
    out = read(dest) if dest.exists() else dict(contract=contract, key=key, rows=[], complete=False, preflight=a.preflight)
    assert out['key'] == key
    if out['complete']: print('ALREADY_COMPLETE', key); return

    torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32 = False
    target = AutoModelForCausalLM.from_pretrained(ROOT / TARGET, dtype=torch.bfloat16, attn_implementation='sdpa',
                                                  local_files_only=True).cuda().eval()
    tok = AutoTokenizer.from_pretrained(ROOT / TARGET, local_files_only=True)
    stops = stop_token_ids(target, tok)
    if a.method == 'ar':
        draft, bs = SimpleNamespace(config=target.config, block_size=1, mask_token_id=0), 1
    else:
        draft = DFlashDraftModel.from_pretrained(ROOT / DRAFT, dtype=torch.bfloat16, attn_implementation='sdpa',
                                                 local_files_only=True).cuda().eval()
        bs = 16

    def ids(row):
        actual = tok.apply_chat_template(row['messages'], tokenize=True, return_dict=False,
                                         add_generation_prompt=True, enable_thinking=False)
        if actual != row['prompt_token_ids']: raise RuntimeError(f"prompt contract changed: {row['id']}")
        return row['prompt_token_ids']

    if a.preflight:  # CPU check of the stored prompt contract for every cohort/warmup row under this runtime
        for row in read(EVAL) + warm: ids(row)
        out['prompt_contract_checked_rows'] = 98
    torch.manual_seed(0)
    for row in warm:
        torch.manual_seed(0)
        dflash_generate(draft, target, torch.tensor([ids(row)], device='cuda'), 64, stops, 0., 1., 0, block_size=bs, return_stats=True)
    done = {r['id'] for r in out['rows']}
    for j, row in enumerate(rows):
        if row['id'] in done: continue
        cap = caps[j] if caps else CAP
        prompt_ids = ids(row)
        x = torch.tensor([prompt_ids], device='cuda')
        torch.manual_seed(0)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        stats = dflash_generate(draft, target, x, cap, stops, 0., 1., 0, block_size=bs, return_stats=True)
        torch.cuda.synchronize(); seconds = time.perf_counter() - t0
        o = stats.output_ids[0, len(prompt_ids):].tolist()
        if not (0 < len(o) <= cap): raise RuntimeError('invalid output length')
        out['rows'].append(dict(id=row['id'], dataset=row['dataset'], bucket=row['bucket'], input_ids=prompt_ids,
                                prompt_tokens=len(prompt_ids), output_ids=o, text=tok.decode(o, skip_special_tokens=True),
                                seconds=seconds, ttft=stats.time_to_first_token, cap=cap,
                                acceptance_lengths=stats.acceptance_lengths,
                                finish_reason='stop' if o[-1] in stops else 'length'))
        write(dest, out)
        print('EVAL', a.method, row['bucket'], row['id'], len(prompt_ids), len(o), f'{seconds:.2f}s', flush=True)
    out.update(complete=True, job_id=os.environ.get('SLURM_JOB_ID'), gpu_name=torch.cuda.get_device_name(),
               peak_cuda_bytes=torch.cuda.max_memory_allocated(), host=os.uname().nodename)
    write(dest, out)
    print('DONE', a.method, key, flush=True)


if __name__ == '__main__':
    main()
