#!/usr/bin/env python3
"""Copy the new target's greedy outputs from existing canonical-evaluator records into one compact JSON (no generation).

Run read-only on the Turing login node (python3, JSON only):  python3 build_sequences.py > data/sequences.json
Sources (README Part A, Text): X6 dev evaluation of the e6_both export (node09) and L1 native dev evaluations (node08).
"""
import hashlib
import json
import sys

S9 = '/scratch/node09/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110/evaluations'
S8 = '/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/l1_lora_sweep_20261107/evaluations'
SOURCES = {
    ('t1', 'math'): f'{S9}/f02ed0a20be5ccfd474cfe96c788fcb2097021d2afb27e6953e2830c933ffb25/part0.json',
    ('t1', 'gsm'): f'{S9}/bae9d10e38d38d483a9a63cd8c784310c549e701d0e19fb04be146626152c7b4/part0.json',
    ('t1', 'code'): f'{S9}/38e9a7e1d1b324f297018c31af65b2a34373205e9426ed68281f7545d95520c0/part0.json',
    ('t1', 'chat'): f'{S9}/c60c7288f23b2aac64fd4abb5fc5b4016330d7068a410948ee153e774684002a/part0.json',
    ('lora', 'math'): f'{S8}/b272c089dc09253b0ac2bd22b080d504fafbeceea552dfb2c9a5bcb7f25b3fbd/part0.json',
    ('lora', 'kicad'): f'{S8}/ca95932292a3b95ff04bdad9710723f8aeff39af53919938aa46d80e1896f1be/part0.json',
    ('lora', 'nanocoder'): f'{S8}/de9b05e1d89ab9203c98d0a257109a68a688b0adfee672f5027340e1e6c72e3e/part0.json',
}


def main():
    out = dict(sources={}, sets={})
    for (setting, task), path in SOURCES.items():
        raw = open(path, 'rb').read()
        r = json.loads(raw)
        c = r['contract']
        assert r['complete'] and c['temperature'] == 0 and c['cap'] == 2048
        if setting == 't1':
            assert c['method'] == 'mapped' and c['checkpoint_sha'].startswith('0a910656') and r['workers'] == 4 and r['worker'] == 0
            assert len(r['rows']) == 32
        else:
            assert c['method'] == 'native' and c['case'].get('l1_split') == 'dev' and r['workers'] == 2 and len(r['rows']) == 64
        out['sources'][f'{setting}/{task}'] = dict(path=path, sha256=hashlib.sha256(raw).hexdigest(), key=r['key'],
                                                  case=c['case'], checkpoint_sha=c['checkpoint_sha'], method=c['method'])
        out['sets'][f'{setting}/{task}'] = [dict(id=x['id'], input_ids=x['input_ids'], output_ids=x['output_ids'],
                                                 acceptance_lengths=x['acceptance_lengths'], finish_reason=x['finish_reason'])
                                            for x in r['rows']]
    json.dump(out, sys.stdout, separators=(',', ':'))


if __name__ == '__main__':
    main()
