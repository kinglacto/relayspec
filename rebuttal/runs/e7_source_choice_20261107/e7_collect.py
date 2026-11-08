#!/usr/bin/env python3
"""E7 stage A: shared Llama-3.2-3B target rollouts (generate) and per-pair paired feature capture (capture --pair T3|T5),
through the UNCHANGED canonical collectors.

  e7_collect.py --stage generate [--preflight]
  e7_collect.py --stage capture --pair {T3,T5} [--preflight]

generate: experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py:generate (original file; vLLM BF16 greedy,
  seed 42, TP1, 128 sequences, 8,192 batched tokens, 8,192 context, prefix cache off, cap 4,096; EOS from the target's
  generation config), with module-level names rebound as in E3: rpc.HERE / rpc.BASE -> this package (outputs, releases,
  frozen cohort hashed by build_contract), rpc.artifact_paths -> the paper list with the collector's own path kept at
  its original location, rpc.prepare -> prepare() below. The target is Llama-3.2-3B-Instruct (configs/T3.json target);
  the rollouts are shared by BOTH candidate pairs (the target, prompts and decoding do not depend on the source drafter).
prepare(): rpc.prepare's logic (frozen rows -> rendered prompt ids -> build_contract -> key/folder -> 6-record
  length-stratified preflight with caps 1/16/64/256/1,024/4,096) with the paper's T3 rendering
  (rollout_vllm/runner_t3.py: enable_thinking=False, date_string='11 Sep 2026'); rpc.prepare itself hard-codes the
  Qwen rendering for any pair other than 'T4', so it cannot render the T3 target unchanged. The rendering is recorded in
  the contract ('e7_rendering').
capture: experiments/paper_expansion_20260919/collect_missing.py:capture (T3: the original module, scope 'T3' = configs/T3.json,
  identical-vocabulary assertion, canonical 25% prompt/response positions; T5: the same function compiled by
  paper_bridge.load with the T4 bridge enabled for 'T5' and configs/T5.json from this package: shared-text-prefix
  alignment, 25% of eligible aligned endpoints). Teacher forcing in Transformers BF16 SDPA of the target (layers
  1/7/13/19/25) and of the pair's source model (Llama-3.1-8B 1/8/15/22/29 or Qwen3-4B 1/9/17/25/33) over the SAME saved
  rollouts; features go to <generation folder>/capture_<pair>/features. Full T5 capture reads the released alignment memo
  (e7_align.py), exactly as capture_t4_cached.py did for the paper's T4 fits.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402

sys.path.insert(0, str(E.T2T4))
import run_pair_collection as rpc  # noqa: E402  (original file; imports paper_expansion common/collect_missing/evaluate)
import collect_missing as cm_original  # noqa: E402

ORIGINAL_COLLECTOR = E.T2T4 / 'run_pair_collection.py'
OUT = HERE   # output root (collections); tests rebind it to a temporary folder
_paper_artifact_paths = rpc.artifact_paths


def artifact_paths(case, pair):
    return [ORIGINAL_COLLECTOR if p == HERE / 'run_pair_collection.py' else p for p in _paper_artifact_paths(case, pair)]


def frozen_rows():
    receipt = E.read(HERE / 'data/frozen/release_receipt.json')
    path = HERE / 'data/frozen/math_train.json'
    if E.sha(path) != receipt['artifact_sha256_before_release_receipt']['math_train.json']:
        raise RuntimeError('frozen cohort changed after release')
    rows = E.read(path)['rows']
    if len(rows) != E.COUNT or len({r['id'] for r in rows}) != E.COUNT:
        raise RuntimeError('expected 16,384 unique prompts')
    return rows


def render(tokenizer, messages):
    """The paper's T3 generator rendering (rollout_vllm/runner_t3.py)."""
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
                                         return_dict=False, date_string=E.LLAMA_DATE)


def prepare(pair, domain, preflight):
    assert pair == E.GEN_PAIR and domain == E.DOMAIN
    case = rpc.resolve_case(SimpleNamespace(pair=pair, size='4b', domain=None, task='chat', method='mapped'))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(rpc.resolve(case['tokenizer']), local_files_only=True)
    prepared = []
    for row in frozen_rows():
        ids = render(tokenizer, row['messages'])
        if len(ids) > 1024 or len(ids) + 4096 > 8192:
            raise RuntimeError('Released prompt violates collection context contract')
        prepared.append({'id': row['id'], 'source_row_id': row['source_row_id'], 'messages': row['messages'], 'prompt_token_ids': ids})
    contract = rpc.build_contract(pair, domain, case, prepared)
    contract['e7_rendering'] = dict(enable_thinking=False, date_string=E.LLAMA_DATE, source='experiments/dflash_phase2_remaining_20260915/rollout_vllm/runner_t3.py',
                                    shared_by_pairs=E.PAIRS)
    key = rpc.digest(contract)
    folder = OUT / ('preflight_pair_collection' if preflight else 'pair_collection') / pair / domain / key
    folder.mkdir(parents=True, exist_ok=True)
    rpc.write(folder / 'contract.json', contract)
    if preflight:
        ranked = sorted(prepared, key=lambda row: len(row['prompt_token_ids']))
        caps = rpc.PREFLIGHT_CAPS
        idx = [round(i * (len(ranked) - 1) / (len(caps) - 1)) for i in range(len(caps))]
        prepared = [dict(ranked[i], cap=cap) for i, cap in zip(idx, caps)]
    return case, tokenizer, prepared, contract, key, folder


def decoded_samples():
    """Preflight only: decoded prompt/response of the 6 preflight rollouts for the manual review (date header, template)."""
    _, tokenizer, prepared, _, key, folder = prepare(E.GEN_PAIR, E.DOMAIN, True)
    rows = []
    for row in prepared:
        r = E.read(folder / 'rollouts' / f"{rpc.digest(row['id'])}.json")
        rows.append(dict(id=r['id'], cap=r.get('cap'), finish=r['finish_reason'], prompt=tokenizer.decode(r['prompt_token_ids']),
                         response=tokenizer.decode(r['output_ids'])[:2000], prompt_tokens=len(r['prompt_token_ids']), response_tokens=len(r['output_ids'])))
    E.node_report('generate/preflight_decoded.json', dict(contract=key, rows=rows))


def bind():
    rpc.HERE = HERE
    rpc.BASE = HERE
    rpc.artifact_paths = artifact_paths
    rpc.prepare = prepare


def capture_module(pair):
    if pair == 'T3':
        return cm_original
    import paper_bridge
    return paper_bridge.load('collect_missing.py', 'e7_collect_missing_bridge')


def pair_case(pair):
    if pair == 'T3':
        return rpc.resolve_case(SimpleNamespace(pair='T3', size='4b', domain=None, task='math', method='mapped'))
    import paper_bridge
    ev = paper_bridge.load('evaluate.py', 'e7_evaluate_bridge_case')
    return ev.resolve_case(SimpleNamespace(pair='T5', size='4b', domain=None, task='math', method='mapped'))


def run_capture(pair, preflight):
    _, tokenizer, prepared, _, key, gen = prepare(E.GEN_PAIR, E.DOMAIN, preflight)
    if not preflight:
        E.require_release(f'pair_collection_{E.GEN_PAIR}_{E.DOMAIN}_{key}_release.json', contract=key)
        summary = E.read(gen / 'generation_summary.json')
        if not (summary.get('complete') and not summary.get('preflight') and summary.get('records') == E.COUNT and summary.get('contract') == key):
            raise RuntimeError(f'generation incomplete: {summary}')
    folder = gen / f'capture_{pair}'
    folder.mkdir(parents=True, exist_ok=True)
    link = folder / 'rollouts'
    if not link.exists():
        link.symlink_to(gen / 'rollouts', target_is_directory=True)
    info = {}
    if pair == 'T5' and not preflight:
        import e7_align
        info = e7_align.bind_memo_reader(gen)
    module = capture_module(pair)
    case = pair_case(pair)
    module.capture(SimpleNamespace(scope=pair, preflight=preflight), case, tokenizer, prepared, folder, key)
    summary = E.read(folder / 'capture_summary.json')
    E.node_report(f"capture/{pair}_{'preflight' if preflight else 'full'}.json",
                  dict(info, pair=pair, generation_contract=key, case=case, config_sha256=E.digest(E.config(pair)), capture_summary=summary,
                       module='original' if pair == 'T3' else 'paper_bridge(collect_missing.py)'))
    if not preflight and not (summary.get('complete') and summary.get('records') == E.COUNT and not summary.get('skipped')):
        raise RuntimeError(f'capture summary inconsistent: {summary}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['generate', 'capture'])
    ap.add_argument('--pair', choices=E.PAIRS)
    ap.add_argument('--preflight', action='store_true')
    a = ap.parse_args()
    E.verify_pins()
    if a.preflight:
        E.guard('collection_preflight_authorized')
    else:
        E.guard('generation_authorized' if a.stage == 'generate' else 'capture_authorized')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Collection requires a recorded Slurm allocation')
    bind()
    if a.stage == 'generate':
        rpc.generate(E.GEN_PAIR, E.DOMAIN, a.preflight)   # full run checks rpc's own collection release (validation/)
        if a.preflight:
            decoded_samples()
    else:
        if a.pair is None:
            raise SystemExit('--pair is required for capture')
        run_capture(a.pair, a.preflight)
    print('E7_COLLECT_DONE', a.stage, a.pair or '', 'preflight' if a.preflight else 'full', flush=True)


if __name__ == '__main__':
    main()
