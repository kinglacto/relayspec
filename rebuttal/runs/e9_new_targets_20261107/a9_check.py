#!/usr/bin/env python3
"""Filter A9 (README 2.1): does the selected adapter actually change the target's greedy outputs? (1 GPU, bounded)

  python rebuttal/runs/e9_new_targets_20261107/a9_check.py --domain {nacha,medical}

16 fit-pool prompts (rows 8-23 of the subset-43 cohort: disjoint from the 128 evaluation prompts and from the 2 warmup
rows) are decoded greedily for 64 new tokens by the base Qwen3-4B and by the same weights with the adapter merged
(evaluate.py's own loading path: BF16, SDPA, PeftModel.from_pretrained(...).merge_and_unload(), base tokenizer,
apply_chat_template(..., enable_thinking=False)). PASS iff >= 12 of the 16 continuations differ. No drafter, no
timing and no speed number is produced. The run loads the target WITHOUT its LoRA, so it needs a9_check_authorized,
which the user grants only as an explicit exception to the 2026-09-08 LoRA deployment target rule (README 2.6).
A target that fails A9 is replaced by the next candidate of the frozen ranking (select_targets.py); this decision
uses only this check, never any speed or acceptance result.
"""
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_e9 import ROOT, DOMAINS, SCOPE, e9_case, read, sha, write  # noqa: E402
import common_e9  # noqa: E402

N, NEW_TOKENS, PASS_MIN = 16, 64, 12


def main():
    d = sys.argv[sys.argv.index('--domain') + 1]
    assert d in DOMAINS
    common_e9.guard('a9_check_authorized')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    torch.manual_seed(0); torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32 = False
    case = e9_case(d)
    rows = read(PKG / f'data/prompt_data/{SCOPE[d]}_subset43.json')['rows'][8:8 + N]
    tok = AutoTokenizer.from_pretrained(ROOT / case['tokenizer'], local_files_only=True)
    ids = [tok.apply_chat_template(r['messages'], tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False) for r in rows]

    def decode(model):
        out = []
        for x in ids:
            t = torch.tensor([x], device='cuda')
            y = model.generate(t, max_new_tokens=NEW_TOKENS, do_sample=False, attention_mask=torch.ones_like(t))
            out.append(y[0, len(x):].tolist())
        return out
    target = AutoModelForCausalLM.from_pretrained(ROOT / case['target'], dtype=torch.bfloat16, attn_implementation='sdpa',
                                                  local_files_only=True).cuda().eval()
    with torch.inference_mode():
        base = decode(target)
        adapted = PeftModel.from_pretrained(target, ROOT / case['adapter'], is_trainable=False).merge_and_unload().eval()
        lora = decode(adapted)
    differ = sum(a != b for a, b in zip(base, lora))
    out = dict(domain=d, prompts=[r['group_id'] for r in rows], new_tokens=NEW_TOKENS, differ=differ, of=N, passed=differ >= PASS_MIN,
               adapter_sha256={f.name: sha(f) for f in sorted((ROOT / case['adapter']).iterdir()) if f.is_file()},
               base_texts=[tok.decode(x) for x in base], lora_texts=[tok.decode(x) for x in lora], job=os.environ.get('SLURM_JOB_ID'))
    write(PKG / f's1/a9/{d}.json', out)
    print('A9', d, f'{differ}/{N} differ', 'PASS' if out['passed'] else 'FAIL', flush=True)


if __name__ == '__main__':
    main()
