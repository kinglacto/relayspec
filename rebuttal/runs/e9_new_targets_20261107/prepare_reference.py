#!/usr/bin/env python3
"""Extract the local paper / L1 records the gates compare against (CPU, local; writes data/reference/ only).

  python3 prepare_reference.py        -> data/reference/*.json, ends with REFERENCE_OK

  table2.json               the five Table 2 LoRA-target cells (x-native, unadapted tau, RelaySpec tau) from
                            ICLR_v2/audit/expansion_data.json['table1'] (rows of kind 'lora'), with the file's SHA-256
  paper_eval_contracts.json the paper's greedy 128-prompt evaluation contracts (experiments/paper_expansion_20260919/
                            evaluations/*/part0.json) for the 4B math/KiCad/NanoCoder and 8B math/CodeAlpaca targets,
                            native and mapped, plus per-prompt digests of the 4B math native inputs/outputs
  paper_fit_contracts.json  the paper's E2 fit contracts of math subset 43 for maps_full, body_r128, fusion_delta (from
                            L1's digest-verified reconstruction, data/reference/paper_fit_contracts.json of L1)
  l1_reference.json         L1's audited math evaluation templates (validation/eval_templates.json), L1's math fit
                            preflight step-1 losses (audit/fit_preflight_audit.json) and the released E2 math
                            collection key (L1 common_l1.PAPER_COLLECTION)
"""
import glob
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_e9 import ROOT, X, digest, read, sha, write  # noqa: E402

L1 = ROOT / 'rebuttal/runs/l1_lora_sweep_20261107'
REF = PKG / 'data/reference'
ADAPTERS = {'model_staging/qwen3_4b_math_lora_20260906/math_grpo': '4b_math', 'experiments/dflash_kicad_mechanism_20260908/adapter': '4b_kicad',
            'experiments/dflash_nanocoder_20260909/adapter': '4b_nanocoder', 'model_staging/qwen3_8b_loras/gsm8k_sumit_seed0': '8b_math',
            'model_staging/qwen3_8b_loras/codealpaca': '8b_codealpaca'}
PAPER_MATH_COLLECTION = 'b71ac7762038935508aca3982fa516c26c285f0572b9c6aa564f8454a5f88050'


def main():
    exp = ROOT / 'ICLR_v2/audit/expansion_data.json'
    rows = [r for r in read(exp)['table1'] if r['kind'] == 'lora']
    names = {'Qwen3-4B + GSM8K LoRA': '4b_math', 'Qwen3-4B + KiCad LoRA': '4b_kicad', 'Qwen3-4B + NanoCoder LoRA': '4b_nanocoder',
             'Qwen3-8B + GSM8K LoRA': '8b_math', 'Qwen3-8B + CodeAlpaca LoRA': '8b_codealpaca'}
    table2 = dict(source='ICLR_v2/audit/expansion_data.json', source_sha256=sha(exp),
                  cells={names[r['target']]: dict(x_native=r['ratio'], native_tau=r['ref_tau'], relayspec_tau=r['mapped_tau'],
                                                  native_tps=r.get('ref_tps'), mapped_tps=r.get('mapped_tps')) for r in rows})
    assert len(table2['cells']) == 5
    write(REF / 'table2.json', table2)
    contracts, math_rows = {}, {}
    for f in sorted(glob.glob(str(X / 'evaluations/*/part0.json'))):
        j = json.loads(Path(f).read_text()); c = j['contract']
        name = ADAPTERS.get(c['case'].get('adapter') or '')
        if not name or c['temperature'] != 0 or j.get('preflight') or len(j['rows']) != 128 or c['method'] not in ('native', 'mapped'):
            continue
        key = f'{name}/{c["method"]}'
        if key not in contracts:
            contracts[key] = dict(file=str(Path(f).relative_to(ROOT)), key=j['key'], contract=c)
            assert digest(c) == j['key']
            if key == '4b_math/native':
                math_rows = {r['id']: dict(input=digest(r['input_ids']), output=r['output_ids'][:2048]) for r in j['rows']}
    assert all(f'{n}/native' in contracts for n in ADAPTERS.values()), sorted(contracts)
    write(REF / 'paper_eval_contracts.json', dict(contracts=contracts, math_native_rows=math_rows))
    pf = read(L1 / 'data/reference/paper_fit_contracts.json')
    fits = {k: pf[k] for k in ('4b_math_subset43_maps_full', '4b_math_subset43_body_r128', '4b_math_subset43_fusion_delta')}
    for k, v in fits.items():
        assert digest(v['contract']) == v['key'], k
    write(REF / 'paper_fit_contracts.json', fits)
    templates = read(L1 / 'validation/eval_templates.json')
    audit = read(L1 / 'audit/fit_preflight_audit.json')
    losses = {c['run']: dict(loss=c['loss'], trainable_parameters=c['trainable_parameters']) for c in audit['cases']
              if c['run'].startswith('4b_math_subset43_') and c['run'].rsplit('_lr', 1)[0].split('_subset43_')[1] in ('maps_full', 'body_r128')}
    assert len(losses) == 2 and audit['passed']
    write(REF / 'l1_reference.json', dict(eval_templates={k: templates[k] for k in ('math/test/native', 'math/test/mapped')},
                                          fit_preflight=losses, paper_math_collection_key=PAPER_MATH_COLLECTION,
                                          sources={'eval_templates.json': sha(L1 / 'validation/eval_templates.json'),
                                                   'fit_preflight_audit.json': sha(L1 / 'audit/fit_preflight_audit.json'),
                                                   'paper_fit_contracts.json': sha(L1 / 'data/reference/paper_fit_contracts.json')}))
    print('table2', {k: round(v['x_native'], 3) for k, v in table2['cells'].items()})
    print('paper eval contracts', sorted(contracts))
    print('REFERENCE_OK')


if __name__ == '__main__':
    main()
