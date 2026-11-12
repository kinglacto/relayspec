#!/usr/bin/env python3
"""Amendment A3 (E7b, 2026-11-11 23:59 IST): data/configs/T6.json, assembled exactly as prepare_data.t5_config() assembled T5.json.

T6 = Llama-3.2-3B-Instruct (target) <- z-lab Qwen3-8B DFlash (source drafter), the same Qwen -> Llama bridge as T5.
  * every TARGET field from configs/T3.json (prepare_data.TARGET_FIELDS; same target, revision, layers 1/7/13/19/25, eval, warmup);
  * every SOURCE field from configs/T2.json, the paper's pair whose SOURCE is the Qwen3-8B DFlash drafter
    (source_model_id Qwen/Qwen3-8B, model_staging/dflash_qwen3_8b/{target,draft}, revisions b968826d / 9b41424b, layers 1/9/17/25/33,
    width 4096); configs/T1.json names the same files as its target/native drafter (cross-checked below);
  * every BRIDGE field (tokenizer_contract 'sequence_bridge_source_labels', mask_token_id, initialization) from configs/T4.json, as T5;
  * every remaining field exactly as T5.json (T3 target pin entries only, no native drafter, execution metadata).
Writes data/configs/T6.json and data/configs/T6_provenance.json; refuses to overwrite.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402
from prepare_data import TARGET_FIELDS  # noqa: E402

SOURCE_FIELDS_T2 = ['source_model_id', 'source_width_expected', 'source_model', 'source_draft', 'source_revision', 'source_draft_revision', 'source_layers']
BRIDGE_FIELDS_T4 = ['tokenizer_contract', 'mask_token_id', 'initialization']


def t6_config():
    t1, t2, t3, t4 = (E.read(E.PHASE2 / f'configs/{p}.json') for p in ('T1', 'T2', 'T3', 'T4'))
    t5 = E.config('T5')
    # T1 names the same Qwen3-8B model / drafter as its target / native drafter
    assert (t1['target_model'], t1['native_draft'], t1['target_revision'], t1['native_draft_revision'], t1['target_width_expected'], t1['native_layers']) == \
        (t2['source_model'], t2['source_draft'], t2['source_revision'], t2['source_draft_revision'], t2['source_width_expected'], t2['source_layers'])
    cfg, prov = {'pair': 'T6'}, {}
    for k in TARGET_FIELDS:
        cfg[k] = t3[k]; prov[k] = 'configs/T3.json'
    for k in SOURCE_FIELDS_T2:
        cfg[k] = t2[k]; prov[k] = 'configs/T2.json (source = Qwen3-8B DFlash; = configs/T1.json target/native_draft)'
    for k in BRIDGE_FIELDS_T4:
        cfg[k] = t4[k]; prov[k] = 'configs/T4.json (Qwen -> Llama bridge, as T5)'
    assert t2['mask_token_id'] == t4['mask_token_id'] == 151669
    for k, v in t5.items():
        if k not in cfg:
            cfg[k] = v; prov[k] = 'data/configs/T5.json (non-source field, as T5)'
    cfg['dimensions_status'] = 'target width from T3 (Llama-3.2-3B, 3072), source width from T2 (Qwen3-8B, 4096)'
    prov['dimensions_status'] = 'written (A3)'
    assert list(cfg) == ['pair'] + [k for k in t5 if k != 'pair'] or set(cfg) == set(t5), set(cfg) ^ set(t5)
    return cfg, dict(t1_sha256=E.sha(E.PHASE2 / 'configs/T1.json'), t2_sha256=E.sha(E.PHASE2 / 'configs/T2.json'),
                     t3_sha256=E.sha(E.PHASE2 / 'configs/T3.json'), t4_sha256=E.sha(E.PHASE2 / 'configs/T4.json'),
                     t5_sha256=E.sha(HERE / 'data/configs/T5.json'), fields=prov,
                     model_pins_from_T2={k: v for k, v in t2['required_pin_files'].items() if 'dflash_qwen3_8b' in k},
                     tokenizer_identity=dict(files=E.QWEN_TOKENIZER_SHA, special_tokens_map_json='absent in both staged Qwen3-4B and Qwen3-8B folders',
                                             checked='node08 + node09 model_staging/dflash_qwen3_{4b,8b}/target, 2026-11-12 ~00:05 IST'))


def main():
    cfg, prov = t6_config()
    for name, value in (('T6.json', cfg), ('T6_provenance.json', prov)):
        dest = HERE / 'data/configs' / name
        if dest.exists():
            raise SystemExit(f'{dest} exists')
        E.write(dest, value)
        print('WROTE', dest)


if __name__ == '__main__':
    main()
