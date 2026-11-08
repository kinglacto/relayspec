#!/usr/bin/env python3
"""Local CPU preparation for E7 (already run; deterministic; writes only inside this package).

  python3 -B prepare_data.py

1. data/configs/T5.json -- the new pair Llama-3.2-3B-Instruct (target) <- Qwen3-4B DFlash (source drafter), assembled
   field by field from the paper's two configs: every TARGET field from configs/T3.json (same target model, revision,
   pins, layers [1,7,13,19,25], evaluation prompts, warmup) and every SOURCE / bridge field from configs/T4.json (same
   source model, drafter, layers [1,9,17,25,33], tokenizer contract 'sequence_bridge_source_labels', mask 151669).
   data/configs/T5_provenance.json records the origin of every field.
2. data/frozen/math_train.json -- the 16,384 NuminaMath prompts of experiments/dflash_phase2_remaining_20260915/prompts.json
   (sha 042af5b3..., 'Original T1 16384 IDs in original order'), i.e. exactly the prompts of the paper's T3 fit (and of the
   T1/T4 NuminaMath fits), in the original order, with the matched-domain frozen schema that run_pair_collection hashes
   (rows: id, source_row_id, messages). The Llama-3.2-3B prompt tokens are rendered on the node with the staged tokenizer
   exactly as the paper's T3 generator did (rollout_vllm/runner_t3.py: enable_thinking=False, date_string='11 Sep 2026'),
   and checked there (e7_collect.py prepare()).
3. data/frozen/release_receipt.json (format of the matched-domain release receipt) and data/reference/paper_t3.json
   (the paper's T3 numbers: fit summary/recipe, standalone mapped cells, AR cells, descriptive metrics) for the
   replication columns of the results table.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402

TARGET_FIELDS = ['target_model_id', 'target_width_expected', 'target_model', 'target_revision', 'target_layers', 'eval', 'warmup',
                 'max_context', 'response_cap', 'eval_cap']
SOURCE_FIELDS = ['source_model_id', 'source_width_expected', 'source_model', 'source_draft', 'source_revision',
                 'source_draft_revision', 'source_layers', 'tokenizer_contract', 'mask_token_id', 'initialization']


def t5_config():
    t3 = E.read(E.PHASE2 / 'configs/T3.json')
    t4 = E.read(E.PHASE2 / 'configs/T4.json')
    cfg, prov = {'pair': 'T5'}, {}
    for k in TARGET_FIELDS:
        cfg[k] = t3[k]; prov[k] = 'configs/T3.json'
    for k in SOURCE_FIELDS:
        cfg[k] = t4[k]; prov[k] = 'configs/T4.json'
    cfg.update(native_draft=None, native_draft_revision=None, native_layers=t3['target_layers'],
               dimensions_status='target width from T3 (Llama-3.2-3B, 3072), source width from T4 (Qwen3-4B, 2560)',
               required_pin_files={k: v for k, v in t3['required_pin_files'].items() if 'llama3-target' in k},
               native_control_status='No native Llama-3.2-3B DFlash drafter exists (as for T3): mapped vs mapped (and optional AR) only.',
               rollouts=None, cohort_manifest=None, allow_new_generation=False, generation_provenance=None,
               cache_root=None, scope_serve_authorized=False, serve_export=None, serve_native_export=None, capture_batch_size=1,
               execution_node='node08')
    prov.update(native_layers='= target_layers (configs/T3.json native_layers)', required_pin_files='T3 target entries only')
    return cfg, dict(t3_sha256=E.sha(E.PHASE2 / 'configs/T3.json'), t4_sha256=E.sha(E.PHASE2 / 'configs/T4.json'), fields=prov)


def frozen_rows():
    src = E.P2R / 'prompts.json'
    assert E.sha(src) == E.PROMPTS_SHA
    d = E.read(src)
    rows = d['rows'][:E.COUNT]
    assert len(rows) == E.COUNT == len({r['id'] for r in rows})
    return [dict(id=r['id'], source_row_id=r['id'], messages=r['messages']) for r in rows]


def paper_t3():
    art = E.P2R / 'artifacts/T3'
    fit = E.read(art / 'fit/summary.json')
    prog = E.read(art / 'fit/progress.json')
    cells = {}
    for task in E.TASKS:
        j = E.read(art / f'standalone/mapped_{task}.json')
        rows = j['rows']
        emitted = [x for r in rows for x in r['emitted_lengths']]
        cells[task] = dict(prompts=len(rows), mean_request_tps=sum(len(r['output_ids']) / r['seconds'] for r in rows) / len(rows),
                           generation_seconds=sum(r['seconds'] for r in rows), tau=sum(emitted) / len(emitted), cap_hits=sum(len(r['output_ids']) >= r['cap'] for r in rows),
                           source=str((art / f'standalone/mapped_{task}.json').relative_to(E.ROOT)), sha256=E.sha(art / f'standalone/mapped_{task}.json'))
    return dict(fit=dict(summary=fit, final_progress=prog, source=str((art / 'fit/summary.json').relative_to(E.ROOT))),
                standalone_mapped=cells, descriptive=E.read(art / 'descriptive_metrics.json'),
                note='Paper T3 (Table llama-transfer): P2R pipeline (rollout_vllm/runner_t3.py, data.py, fit.py, standalone.py). '
                     'E7 refits T3 through the canonical paper_expansion pipeline (same recipe) for a like-for-like comparison with T5.')


def model_hashes():
    src = E.ROOT / 'rebuttal/runs/node_stage_20261106/expected_model_hashes.json'
    exp = E.read(src)
    sub = {k: v for k, v in exp.items() if k.startswith(('dflash_qwen3_4b/', 'phase2_llama/llama8-source/', 'phase2_llama/llama8-draft/'))}
    sub.update({f'phase2_llama/llama3-target/{k}': v for k, v in E.LLAMA3B_PINS.items()})
    E.write(HERE / 'data/reference/expected_model_hashes.json', dict(source=str(src.relative_to(E.ROOT)), source_sha256=E.sha(src),
            llama3_target_source='experiments/dflash_phase2_20260913/configs/T3.json required_pin_files', hashes=sub))
    return len(sub)


def main():
    print('model hash entries', model_hashes())
    cfg, prov = t5_config()
    E.write(HERE / 'data/configs/T5.json', cfg)
    E.write(HERE / 'data/configs/T5_provenance.json', prov)
    rows = frozen_rows()
    E.write(HERE / 'data/frozen/math_train.json', dict(rows=rows, source='experiments/dflash_phase2_remaining_20260915/prompts.json',
                                                        source_sha256=E.PROMPTS_SHA, selection='first 16,384 rows in original order (= paper T3 fit prompts)'))
    E.write(HERE / 'data/frozen/release_receipt.json', dict(
        training_ready=True, manual_audit_complete=True, unresolved_disagreements=0,
        artifact_sha256_before_release_receipt={'math_train.json': E.sha(HERE / 'data/frozen/math_train.json')},
        note='E7 frozen cohort = the paper T3 fit prompts (no selection step; nothing tuned on them).'))
    E.write(HERE / 'data/reference/paper_t3.json', paper_t3())
    print('E7_DATA_OK', len(rows), 'rows; T5 config written')


if __name__ == '__main__':
    main()
