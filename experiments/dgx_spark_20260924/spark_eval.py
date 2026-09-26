#!/usr/bin/env python3
"""Hardware-generalization evaluation of the Qwen3-4B LoRA-target rows on a DGX Spark (GB10).

A port of experiments/paper_expansion_20260919/evaluate.py restricted to the 4B LoRA
targets. The generation call, timer boundary, warmup, seeding, prompt rendering,
precision and cap are unchanged; the Turing-only release gates and Slurm guards are
removed. One cohort = one method/checkpoint x domain x timing pass over all 128 prompts.
Results: results/<domain>/<cohort>.json under the relayspec root.
"""
import argparse, hashlib, importlib.metadata, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
CASE = {
    'math': dict(adapter='model_staging/qwen3_4b_math_lora_20260906/math_grpo', tokenizer='model_staging/dflash_qwen3_4b/target'),
    'kicad': dict(adapter='experiments/dflash_kicad_mechanism_20260908/adapter', tokenizer='model_staging/dflash_qwen3_4b/target'),
    'nanocoder': dict(adapter='experiments/dflash_nanocoder_20260909/adapter', tokenizer='experiments/dflash_nanocoder_20260909/adapter'),
}
TARGET, DRAFT = 'model_staging/dflash_qwen3_4b/target', 'model_staging/dflash_qwen3_4b/draft'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp'); tmp.write_text(json.dumps(v)); tmp.replace(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=list(CASE))
    ap.add_argument('--cohorts', required=True, help='comma list of method[:checkpoint]:pass, e.g. native:0,mapped:original:0,ar:0')
    ap.add_argument('--limit', type=int, default=128, help='bounded check only; full runs use 128')
    ap.add_argument('--cap', type=int, default=2048)
    a = ap.parse_args()
    c = CASE[a.domain]
    rows = read(ROOT / f'experiments/dflash_auf32_20260912/setup/{a.domain}_eval.json'); assert len(rows) == 128
    warm = read(ROOT / f'experiments/dflash_auf32_20260912/setup/{a.domain}_train.json')[:2]; assert warm
    if a.limit < 128:
        ordered = sorted(rows, key=lambda r: len(json.dumps(r)))
        rows = [ordered[round(i * 127 / max(1, a.limit - 1))] for i in range(a.limit)]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from safetensors.torch import load_file
    from peft import PeftModel
    sys.path.insert(0, str(ROOT / 'experiments/dflash_transformers_20260912/upstream'))
    from dflash.model import DFlashDraftModel, dflash_generate
    from dflash.benchmark import stop_token_ids
    torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32 = False
    target = AutoModelForCausalLM.from_pretrained(ROOT / TARGET, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).cuda().eval()
    target = PeftModel.from_pretrained(target, ROOT / c['adapter'], is_trainable=False).merge_and_unload().eval()
    tok = AutoTokenizer.from_pretrained(ROOT / c['tokenizer'], local_files_only=True)
    stops = stop_token_ids(target, tok)

    def ids(row):
        return row.get('prompt_token_ids') or tok.apply_chat_template(row['messages'], tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)

    base = dict(domain=a.domain, cap=a.cap, limit=a.limit, temperature=0, top_p=1, top_k=0, seed=0, precision='bfloat16', attention='sdpa',
                timer='cuda-synchronized dflash_generate only; prompt tensor built before, CPU conversion after',
                eval_sha=sha(ROOT / f'experiments/dflash_auf32_20260912/setup/{a.domain}_eval.json'),
                gpu=torch.cuda.get_device_name(), host=os.uname().nodename,
                versions={n: importlib.metadata.version(n) for n in ['torch', 'transformers', 'peft', 'safetensors']},
                code_sha=sha(__file__), upstream_sha=sha(ROOT / 'experiments/dflash_transformers_20260912/upstream/dflash/model.py'))
    for spec in a.cohorts.split(','):
        parts = spec.split(':'); method, rpass = parts[0], int(parts[-1]); ck = parts[1] if method == 'mapped' else None
        name = f"{method}{'_' + ck if ck else ''}_p{rpass}" + ('' if a.limit == 128 else f'_limit{a.limit}')
        dest = ROOT / 'results' / a.domain / f'{name}.json'
        if dest.exists() and read(dest).get('complete'):
            print('SKIP', name, flush=True); continue
        if method == 'ar':
            draft, bs = SimpleNamespace(config=target.config, block_size=1, mask_token_id=0), 1
        else:
            draft = DFlashDraftModel.from_pretrained(ROOT / DRAFT, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).cuda().eval()
            bs = 16
            if method == 'mapped':
                path = ROOT / 'ckpt' / f'{a.domain}_{ck}.safetensors'
                _, unexpected = draft.load_state_dict(load_file(str(path)), strict=False); assert not unexpected
        contract = dict(base, method=method, checkpoint=ck, timing_pass=rpass,
                        checkpoint_sha=sha(ROOT / 'ckpt' / f'{a.domain}_{ck}.safetensors') if ck else None)
        torch.manual_seed(0)
        for row in warm:
            torch.manual_seed(0)
            dflash_generate(draft, target, torch.tensor([ids(row)], device='cuda'), 64, stops, 0., 1., 0, block_size=bs, return_stats=True)
        out = dict(contract=contract, rows=[], complete=False)
        for row in rows:
            rid = row.get('group_id', row.get('id'))
            prompt_ids = ids(row)
            x = torch.tensor([prompt_ids], device='cuda')
            torch.manual_seed(0)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            stats = dflash_generate(draft, target, x, a.cap, stops, 0., 1., 0, block_size=bs, return_stats=True)
            torch.cuda.synchronize(); seconds = time.perf_counter() - t0
            o = stats.output_ids[0, len(prompt_ids):].tolist()
            out['rows'].append(dict(id=rid, input_ids=prompt_ids, output_ids=o, seconds=seconds, acceptance_lengths=stats.acceptance_lengths,
                                    finish_reason='stop' if o and o[-1] in stops else 'length'))
        out.update(complete=True, peak_cuda_bytes=torch.cuda.max_memory_allocated())
        write(dest, out)
        tps = sum(len(r['output_ids']) / r['seconds'] for r in out['rows']) / len(out['rows'])
        print('DONE', a.domain, name, f'{tps:.2f} tok/s', flush=True)
        del draft; torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
