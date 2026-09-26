#!/usr/bin/env python3
"""CPU-only node check: re-render every frozen Spec-Bench prompt under the NODE runtime (Slurm job, no GPU).

The frozen prompt_token_ids were rendered locally (transformers 5.3.0 / tokenizers 0.22.2); the node venv
has newer versions.  The canonical evaluator consumes the stored IDs, so a difference would not change what
is decoded, but it would mean the node runtime renders the Qwen3 template differently.  This job re-renders
(1) all 480 cohort prompts, (2) every row of the four shard files and (3) the historical T1 confirmation and
warmup cohorts with the builder rule and with the evaluator's fallback rule, on the node tokenizer
(model_staging/dflash_qwen3_8b/target), and writes tokcheck/node_render.json.  audit_preflights.py requires
it to report zero mismatches.  Gated by evaluation_preflight_authorized.
"""
import hashlib, importlib.metadata, json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    policy = json.loads((HERE / 'execution_policy.json').read_text())
    if not policy.get('evaluation_preflight_authorized'):
        raise SystemExit('evaluation_preflight_authorized is false; not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise SystemExit('requires a recorded Slurm allocation')
    from transformers import AutoTokenizer
    tdir = ROOT / 'model_staging/dflash_qwen3_8b/target'
    tok = AutoTokenizer.from_pretrained(tdir, local_files_only=True)

    def builder(text):
        s = tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
        return tok.encode(s, add_special_tokens=False)

    def fallback(messages):
        out = tok.apply_chat_template(messages, tokenize=True, return_dict=False,
                                      add_generation_prompt=True, enable_thinking=False)
        return list(out['input_ids'] if isinstance(out, dict) else out)

    sel = json.loads((HERE / 'cohort_selection.json').read_text())
    files = {'cohort': sel['cohort'], **{f'shard{i}': p for i, p in enumerate(sel['shards'])}}
    hist = ROOT / 'experiments/dflash_phase2_20260913/data/workloads/qwen'
    for n in ['chat_confirmation', 'math_confirmation', 'gsm_confirmation', 'code_confirmation', 'warmup']:
        files[f'historical_{n}'] = str((hist / f'{n}.json').relative_to(ROOT))
    report = dict(job_id=os.environ.get('SLURM_JOB_ID'), host=os.uname().nodename,
                  versions={k: importlib.metadata.version(k) for k in ['transformers', 'tokenizers', 'torch']},
                  tokenizer_json_sha256=sha(tdir / 'tokenizer.json'), tokenizer_config_sha256=sha(tdir / 'tokenizer_config.json'),
                  files={})
    total_bad = 0
    for name, rel in files.items():
        rows = json.loads((ROOT / rel).read_text())
        bad_b = [r['id'] for r in rows if builder(r['messages'][0]['content']) != r['prompt_token_ids']]
        bad_f = [r['id'] for r in rows if fallback(r['messages']) != r['prompt_token_ids']]
        report['files'][name] = dict(path=rel, sha256=sha(ROOT / rel), rows=len(rows),
                                     builder_mismatch=bad_b, fallback_mismatch=bad_f)
        total_bad += len(bad_b) + len(bad_f)
    report['total_mismatches'] = total_bad
    report['passed'] = total_bad == 0
    out = HERE / 'tokcheck/node_render.json'; out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + '\n')
    print('TOKCHECK', 'PASS' if report['passed'] else 'FAIL', total_bad, report['versions'])


if __name__ == '__main__':
    main()
