#!/usr/bin/env python3
"""L5 feasibility and prompt-identity check (CPU, local). Writes data/offtask_rendering.json.

  python3 -B render_offtask.py

evaluate.py renders every Table-2 prompt from its chat messages with the TARGET's tokenizer:
  tok.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)
(canonical case: GSM8K and KiCad use the base Qwen3-4B tokenizer, NanoCoder the adapter's tokenizer and template).
This script renders all 3 x 3 (target, workload) combinations with local copies of exactly those tokenizer files
(SHA-256 equal to the artifact_sha256 entries of L1's audited evaluation templates) and compares each rendering with
the input_ids recorded in the paper's own Table-2 evaluation records of the WORKLOAD. On-task equality validates the
local renderer; off-task equality shows that an L5 cell feeds the workload's exact Table-2 prompt tokens, so the only
change from the workload's own evaluation is the target LoRA (and the drafter). audit_evals.py checks the bounded
preflights against the same paper records.
"""
import glob
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l45 import ROOT, X, L1, DOMAINS, EVAL_FILE, EVAL_SHA, digest, read, sha, write  # noqa: E402

LOCAL_TOKENIZER = {'base': ROOT / 'model_staging/dflash_qwen3_4b/target', 'nanocoder': ROOT / 'model_staging/nanocoder_v1/adapter'}
TOKENIZER_OF = {'math': 'base', 'kicad': 'base', 'nanocoder': 'nanocoder'}
NODE_TOKENIZER = {'base': 'model_staging/dflash_qwen3_4b/target', 'nanocoder': 'experiments/dflash_nanocoder_20260909/adapter'}
FILES = ['tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'chat_template.jinja']


def paper_inputs():
    """input_ids of the paper's own greedy 128-prompt 4B evaluation records, per workload (first record found)."""
    out = {}
    for f in sorted(glob.glob(str(X / 'evaluations/*/part0.json'))):
        j = json.loads(Path(f).read_text()); c = j['contract']; case = c['case']
        if not case.get('adapter') or 'dflash_qwen3_4b' not in case.get('target', '') or c['temperature'] != 0:
            continue
        if j.get('preflight') or len(j['rows']) != 128:
            continue
        d = next(x for x in DOMAINS if case['eval'] == EVAL_FILE[x])
        assert c['eval_sha'] == EVAL_SHA[d]
        out.setdefault(d, ({r['id']: r['input_ids'] for r in j['rows']}, Path(f).parent.name))
    assert sorted(out) == sorted(DOMAINS)
    return out


def tokenizer_hashes_match():
    templates = read(L1 / 'validation/eval_templates.json')
    result = {}
    for name, local in LOCAL_TOKENIZER.items():
        d = 'nanocoder' if name == 'nanocoder' else 'math'
        art = templates[f'{d}/test/native']['artifact_sha256']
        node = f'/tmp/yashas.kotre/spec_decode/{NODE_TOKENIZER[name]}/'
        checked = {}
        for fn in FILES:
            key = node + fn
            if key in art:
                assert (local / fn).is_file(), f'{local / fn} missing'
                checked[fn] = sha(local / fn) == art[key]
        assert checked and all(checked.values()), (name, checked)
        result[name] = checked
    return result


def main():
    from transformers import AutoTokenizer
    hashes = tokenizer_hashes_match()
    toks = {k: AutoTokenizer.from_pretrained(str(v), local_files_only=True) for k, v in LOCAL_TOKENIZER.items()}
    paper = paper_inputs()
    cells = {}
    for w in DOMAINS:
        assert sha(ROOT / EVAL_FILE[w]) == EVAL_SHA[w]
        rows = read(ROOT / EVAL_FILE[w]); assert len(rows) == 128
        ref, record = paper[w]
        for t in DOMAINS:
            tok = toks[TOKENIZER_OF[t]]
            ids = [tok.apply_chat_template(r['messages'], tokenize=True, return_dict=False, add_generation_prompt=True,
                                           enable_thinking=False) for r in rows]
            equal = sum(ids[i] == ref[r['group_id']] for i, r in enumerate(rows))
            cells[f'{t}->{w}'] = dict(target=t, workload=w, tokenizer=NODE_TOKENIZER[TOKENIZER_OF[t]], on_task=t == w,
                                      equal_to_workload_paper_inputs=equal, prompts=len(rows),
                                      mean_prompt_tokens=sum(map(len, ids)) / len(ids), max_prompt_tokens=max(map(len, ids)),
                                      token_ids_digest=digest(ids), paper_record=record)
            print(f'target {t:<9} workload {w:<9} equal to the workload\'s paper inputs {equal}/128  '
                  f'mean {cells[f"{t}->{w}"]["mean_prompt_tokens"]:.1f} max {cells[f"{t}->{w}"]["max_prompt_tokens"]}')
    import transformers
    ok = all(c['equal_to_workload_paper_inputs'] == 128 for c in cells.values())
    write(PKG / 'data/offtask_rendering.json', dict(passed=ok, transformers_local=transformers.__version__,
                                                    tokenizer_files_equal_to_l1_templates=hashes, cells=cells))
    print('RENDERING_IDENTICAL' if ok else 'RENDERING_DIFFERS (see data/offtask_rendering.json)')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
