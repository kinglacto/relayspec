#!/usr/bin/env python3
"""Greedy DFlash speculative-decoding smoke check using the canonical evaluator's code path.

Mirrors experiments/paper_expansion_20260919/evaluate.py (pinned Transformers DFlash upstream,
bf16 + SDPA, TF32 off, chat template with enable_thinking=False, 2 warmup prompts at cap 64,
CUDA-synchronized timer around generation only, AR baseline = block_size 1) but without the
execution guard / audited-release requirement, and on a bounded prompt subset and cap.
Run from the repository root. Writes one JSON summary (default: smoke_dflash_result.json).
"""
import argparse, importlib.metadata, json, statistics, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path.cwd()


def versions():
    out = {}
    for name in ['torch', 'transformers', 'peft', 'safetensors', 'accelerate', 'tokenizers', 'vllm',
                 'flashinfer-python', 'triton', 'numpy', 'huggingface_hub']:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def import_check(module):
    r = subprocess.run([sys.executable, '-c', f'import {module}; print(getattr({module}, "__version__", "ok"))'],
                       capture_output=True, text=True, timeout=600)
    return dict(ok=r.returncode == 0, out=(r.stdout.strip() or r.stderr.strip()[-400:]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--target', default='model_staging/dflash_qwen3_4b/target')
    p.add_argument('--draft', default='model_staging/dflash_qwen3_4b/draft')
    p.add_argument('--prompts', default='experiments/dflash_phase2_20260913/data/workloads/qwen/math_development.json')
    p.add_argument('--warmup', default='experiments/dflash_phase2_20260913/data/workloads/qwen/math_warmup.json')
    p.add_argument('--n', type=int, default=16)
    p.add_argument('--cap', type=int, default=256)
    p.add_argument('--methods', default='ar,native')
    p.add_argument('--out', default='smoke_dflash_result.json')
    p.add_argument('--skip-import-checks', action='store_true')
    a = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(ROOT / 'experiments/dflash_transformers_20260912/upstream'))
    from dflash.model import DFlashDraftModel, dflash_generate
    from dflash.benchmark import stop_token_ids

    summary = dict(versions=versions(), gpu=torch.cuda.get_device_name(), python=sys.version.split()[0],
                   torch_cuda=torch.version.cuda, args=vars(a))
    try:
        summary['driver'] = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                           capture_output=True, text=True).stdout.strip()
    except Exception as e:  # noqa: BLE001
        summary['driver'] = repr(e)
    if not a.skip_import_checks:
        summary['import_checks'] = {m: import_check(m) for m in ['vllm', 'flashinfer', 'peft']}
        print('IMPORT_CHECKS', json.dumps(summary['import_checks']), flush=True)

    torch.manual_seed(0); torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32 = False
    t = time.perf_counter()
    target = AutoModelForCausalLM.from_pretrained(ROOT / a.target, dtype=torch.bfloat16, attn_implementation='sdpa',
                                                  local_files_only=True).cuda().eval()
    tok = AutoTokenizer.from_pretrained(ROOT / a.target, local_files_only=True)
    draft_model = DFlashDraftModel.from_pretrained(ROOT / a.draft, dtype=torch.bfloat16, attn_implementation='sdpa',
                                                   local_files_only=True).cuda().eval()
    summary['load_seconds'] = round(time.perf_counter() - t, 2)
    stops = stop_token_ids(target, tok)

    def ids(row):
        return row.get('prompt_token_ids') or tok.apply_chat_template(row['messages'], tokenize=True, return_dict=False,
                                                                       add_generation_prompt=True, enable_thinking=False)

    rows = json.loads((ROOT / a.prompts).read_text())[:a.n]
    warm = json.loads((ROOT / a.warmup).read_text())[:2]
    results = {}
    for method in a.methods.split(','):
        draft = SimpleNamespace(config=target.config, block_size=1, mask_token_id=0) if method == 'ar' else draft_model
        bs = 1 if method == 'ar' else 16

        def call(row, cap):
            torch.manual_seed(0)
            return dflash_generate(draft, target, torch.tensor([ids(row)], device='cuda'), cap, stops, 0., 1., 0,
                                   block_size=bs, return_stats=True)
        for row in warm:
            call(row, 64)
        per = []
        for row in rows:
            prompt_ids = ids(row)
            x = torch.tensor([prompt_ids], device='cuda'); torch.manual_seed(0)
            torch.cuda.synchronize(); s = time.perf_counter()
            stats = dflash_generate(draft, target, x, a.cap, stops, 0., 1., 0, block_size=bs, return_stats=True)
            torch.cuda.synchronize(); sec = time.perf_counter() - s
            out = stats.output_ids[0, len(prompt_ids):].tolist()
            acc = list(stats.acceptance_lengths or [])
            per.append(dict(id=row.get('id'), seconds=sec, tokens=len(out), output_ids=out,
                            mean_acceptance=(statistics.mean(acc) if acc else None)))
            print('SMOKE', method, row.get('id', '')[:12], f'{sec:.2f}s', len(out), 'tok', flush=True)
        tot_tok = sum(r['tokens'] for r in per); tot_s = sum(r['seconds'] for r in per)
        accs = [r['mean_acceptance'] for r in per if r['mean_acceptance'] is not None]
        results[method] = dict(prompts=len(per), total_tokens=tot_tok, total_seconds=round(tot_s, 3),
                               tokens_per_second=round(tot_tok / tot_s, 2),
                               mean_acceptance_length=(round(statistics.mean(accs), 3) if accs else None), rows=per)
    if 'ar' in results and 'native' in results:
        same = [x['output_ids'] == y['output_ids'] for x, y in zip(results['ar']['rows'], results['native']['rows'])]
        prefix = []
        for x, y in zip(results['ar']['rows'], results['native']['rows']):
            k = 0
            while k < min(len(x['output_ids']), len(y['output_ids'])) and x['output_ids'][k] == y['output_ids'][k]:
                k += 1
            prefix.append(k / max(1, max(len(x['output_ids']), len(y['output_ids']))))
        summary['greedy_identical_outputs'] = f'{sum(same)}/{len(same)}'
        summary['mean_common_prefix_fraction'] = round(statistics.mean(prefix), 4)
        summary['speedup_tokens_per_second'] = round(results['native']['tokens_per_second'] / results['ar']['tokens_per_second'], 3)
    summary['peak_cuda_gib'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    summary['results'] = results
    Path(a.out).write_text(json.dumps(summary, indent=1) + '\n')
    brief = {k: v for k, v in summary.items() if k != 'results'}
    brief['results'] = {m: {k: v for k, v in r.items() if k != 'rows'} for m, r in results.items()}
    print('SMOKE_SUMMARY ' + json.dumps(brief), flush=True)


if __name__ == '__main__':
    main()
