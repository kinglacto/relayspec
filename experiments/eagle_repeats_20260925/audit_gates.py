#!/usr/bin/env python3
"""Read-only review aid for the bounded gates (run locally; fetches small JSONs with ssh cat).

  --stage capture : staging audits + capture-gate summaries (4 records per subset: shortest/longest
                    response, longest prompt, first). Checks finite shapes were written, every
                    selected record came from the staged E2 subset and active-LoRA vs disabled-LoRA
                    features differ.
  --stage fit     : 2-update gate fit (finite loss, OOV counters) and cap-64 preflight evaluation with
                    posterior audit; compares preflight outputs with the saved native-EAGLE gate
                    outputs (dflash_ready_20260913) and the seed-42 AUF gate outputs.
Writes audit/<stage>_gate_review.json. It never writes a release; see make_release.py.
"""
import argparse, json, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOST = 'yashas.kotre@turing.iiit.ac.in'
NODE = dict(math='node08', nanocoder='node08', kicad='node09')
REL = 'experiments/eagle_repeats_20260925'


def fetch(d, rel):
    p = subprocess.run(['ssh', '-o', 'BatchMode=yes', HOST, f'cat /scratch/{NODE[d]}/yashas.kotre/spec_decode/{rel}'],
                       capture_output=True, text=True)
    return json.loads(p.stdout) if p.returncode == 0 else None


def prefix(a, b):
    n = min(len(a), len(b)); k = next((i for i in range(n) if a[i] != b[i]), n)
    return dict(match=a[:n] == b[:n], first_difference=None if a[:n] == b[:n] else k, compared=n)


def capture_review(d, s):
    st = fetch(d, f'{REL}/audit/stage_{d}_subset{s}.json')
    g = fetch(d, f'{REL}/capture/subset{s}/validation/{d}/summary.json')
    out = dict(stage=st and {k: st[k] for k in ('new', 'reused', 'truncated', 'response_tokens', 'check_only')}, gate=None, checks={})
    if g:
        out['gate'] = dict(examples=g['examples'], layers=g['hidden_tuple_indices'], wall=g['wall_seconds_this_attempt'],
                           records=[{k: r[k] for k in ('group_id', 'prompt_length', 'response_length', 'base_adapted_relative_difference', 'source')} for r in g['audit']])
        out['checks'] = dict(stage_ok=bool(st) and st['new'] + st['reused'] == 4096 and not st['check_only'],
                             complete=g['complete'], four_records=g['examples'] == 4, taps=g['hidden_tuple_indices'] == [2, 18, 33],
                             lora_changes_features=all(r['base_adapted_relative_difference'] > 0 for r in g['audit']),
                             sources_are_subset=all(f'sources/{d}_subset{s}/' in r['source'] for r in g['audit']))
    out['passed_automatic'] = bool(out['checks']) and all(out['checks'].values())
    return out


def fit_review(d, s):
    g = fetch(d, f'{REL}/fit/subset{s}/gate/{d}/summary.json')
    e = fetch(d, f'{REL}/fit/subset{s}/validation_eval/{d}_eagle.json')
    pa = fetch(d, f'{REL}/fit/subset{s}/validation_eval/{d}_posterior_audit.json')
    native = {r['group_id']: r['output_ids'] for r in json.loads((ROOT / f'experiments/dflash_ready_20260913/measurements/qwen4b_{d}_eagle3_gate_part0.json').read_text())['rows']}
    s42 = {r['group_id']: r['output_ids'] for r in json.loads((ROOT / f'experiments/phase1_eagle_auf_20260916/validation_eval/{d}_eagle.json').read_text())['rows']}
    out = dict(fit=g and dict(updates=len(g['history']), losses=[h['mean_example_loss'] for h in g['history']],
                              supervised=g['history'][-1]['supervised'], oov=g['history'][-1]['oov'], trainable=g['trainable_parameters']),
               eval=None, checks={})
    if e:
        rows = e['rows']
        out['eval'] = dict(requests=len(rows), cap=e['cap'], export_sha256=e['export_sha256'],
                           vs_native_gate=[dict(group_id=r['group_id'], **prefix(r['output_ids'], native[r['group_id']])) for r in rows if r['group_id'] in native],
                           vs_seed42_gate=[dict(group_id=r['group_id'], **prefix(r['output_ids'], s42[r['group_id']])) for r in rows if r['group_id'] in s42],
                           text_samples=[r['text'][:300] for r in rows[:2]])
    import math
    out['checks'] = dict(fit_two_updates=bool(g) and len(g['history']) == 2 and g['trainable_parameters'] == 19660800,
                         finite_loss=bool(g) and all(math.isfinite(h['mean_example_loss']) for h in g['history']),
                         eval_complete=bool(e) and e['complete'] and e['preflight'] and e['cap'] == 64,
                         posterior_audit=bool(pa) and pa['passed'] and pa['all_accepted_tokens_match_live_target_argmax'])
    out['passed_automatic'] = all(out['checks'].values())
    out['note'] = 'Output mismatches vs native are possible near numerical ties; review them as in the seed-42 run (diagnose.py) before release.'
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['capture', 'fit'], required=True); a = ap.parse_args()
    rev = {f'{d}_subset{s}': (capture_review if a.stage == 'capture' else fit_review)(d, s) for d in NODE for s in (43, 44)}
    dest = HERE / 'audit' / f'{a.stage}_gate_review.json'; dest.write_text(json.dumps(rev, indent=2) + '\n')
    for k, v in rev.items():
        print(k, 'AUTO-PASS' if v['passed_automatic'] else 'CHECK', v['checks'])
    print('wrote', dest)


if __name__ == '__main__':
    main()
