#!/usr/bin/env python3
"""Machine audits (CPU, on node08 where the outputs live). Writes audit/<stage>_audit.json.

  --stage preflight : 6 seed-arm fit preflights (3 updates, n=8) + S4 preflight (stop after 2 updates) + S1/S3/S4 preflights
  --stage fits      : every full X6 fit present so far (6,144 updates) and the S4 rerun (2,048 updates)
Checks per fit: summary complete/update count; cell = paper cell T1_mse25_n16384_e3_lr0.001 with only id + 'rebuttal'
changed; instrumentation counts and finiteness; initial maps (interface.pt 'initial') bit-equal to
interfaces.initial_maps(seed) recomputed with the unmodified function; data order: every rank's recorded batch indices
equal order[step*8+micro*4+rank*2 : +2] with order = concatenation of random.Random(seed+epoch).shuffle(range(n)).
"""
import argparse
import copy
import math
import random
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6 as X  # noqa: E402
import features_x6 as FX  # noqa: E402

T = X.T


def expected_order(n, seed, epochs=3):
    order = []
    for e in range(epochs):
        part = list(range(n))
        random.Random(seed + e).shuffle(part)
        order.extend(part)
    return order


def tensor_sha(t):
    import hashlib
    return hashlib.sha256(t.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()


def init_maps_cuda():
    """GPU: digests of the unmodified interfaces.initial_maps(2560, 4096, seed, device='cuda') (the trainer builds the
    Interface on the drafter's CUDA fc weight, so the generator is a CUDA generator), plus the T1o seed-42 runs' maps."""
    import torch
    FX.phase2()
    import interfaces
    out = {str(s): tensor_sha(interfaces.initial_maps(2560, 4096, s, device='cuda')) for s in (42, 43, 44)}
    for k, d in X.fit_dirs().items():
        if k[1] == 42:
            out[f't1o_{k[0]}_s42'] = tensor_sha(torch.load(d / 'interface.pt', weights_only=True, map_location='cpu')['initial'])
    out['t1o_seed42_equal_recomputed'] = all(out[f't1o_{k}_s42'] == out['42'] for k in X.E6)
    X.write(PKG / 'audit/init_maps_cuda.json', out)
    print('INIT_MAPS', out)


def check_fit(arm, preflight, failures, info):
    import torch
    a = X.ARMS[arm]
    d = X.run_dir(arm, preflight)
    n = 8 if preflight else a['examples']
    s4 = a['s4']
    stop = (X.S4_PREFLIGHT_UPDATES if preflight else a['max_updates']) if s4 else None
    updates = stop if s4 else n * 3 // 8
    rec = dict(run_dir=str(d))
    if not s4:
        sm = d / 'summary.json'
        if not sm.is_file():
            failures.append(f'{arm}: summary missing')
            info[arm] = rec
            return
        s = X.read(sm)
        rec.update(updates=s['updates'], first_loss=s['history'][0]['loss'], last_loss=s['history'][-1]['loss'],
                   training_seconds=s['training_seconds'])
        if not s['complete'] or s['updates'] != updates or s['preflight_only'] != preflight:
            failures.append(f'{arm}: summary updates {s["updates"]} != {updates} or incomplete')
        base = next(f for f in X.read(T.MSE25 / 'manifest.json')['fits'] if f['id'] == a['base_cell'])
        cell = copy.deepcopy(s['cell'])
        reb = cell.pop('rebuttal', None)
        ref = copy.deepcopy(base)
        ref['loss'] = 'mse'
        ref['recipe'] = dict(ref['recipe'], examples=a['examples'], anchors=None, sampling_fraction=.25, segment='prompt_response')
        ref['id'] = a['cell']
        if cell != ref:
            failures.append(f'{arm}: cell differs from the paper cell beyond id: {T.field_diff(cell, ref)}')
        if not reb or reb.get('seed') != a['seed'] or reb.get('eq5') != a['eq5']:
            failures.append(f'{arm}: rebuttal block {reb}')
        if not preflight:
            exp = d / 'export/overrides.safetensors'
            rec['export_sha256'] = X.sha(exp) if exp.is_file() else None
            if not rec['export_sha256']:
                failures.append(f'{arm}: export missing')
        if not all(math.isfinite(h['loss']) for h in s['history']):
            failures.append(f'{arm}: non-finite loss')
        it = torch.load(d / 'interface.pt', weights_only=True, map_location='cpu')
        ref = X.read(PKG / 'audit/init_maps_cuda.json')
        got = tensor_sha(it['initial'])
        rec['initial_maps_sha256'] = got
        rec['initial_maps_equal_seed'] = got == ref[str(a['seed'])]
        if not rec['initial_maps_equal_seed']:
            failures.append(f'{arm}: initial maps differ from interfaces.initial_maps(seed={a["seed"]}, cuda)')
    insts = sorted(d.glob('instrumentation_*.json'))
    if not insts:
        failures.append(f'{arm}: instrumentation missing')
    else:
        inst = X.read(insts[-1])
        ne, ng = inst['eq5_terms']['count'], inst['grad_norm']['count']
        rec.update(eq5_records=ne, grad_records=ng, eq5_mode=inst['eq5_mode'])
        if inst['eq5_mode'] != a['eq5'] or ne != 2 * updates or ng != updates:
            failures.append(f'{arm}: instrumentation counts {ne}/{ng} for {updates} updates, mode {inst["eq5_mode"]}')
        vals = [v for row in inst['eq5_terms']['values'] for v in row] + [r[0] for r in inst['grad_norm']['values']]
        if not all(math.isfinite(v) for v in vals):
            failures.append(f'{arm}: non-finite instrumentation')
        rec['first_update_terms_rank0'] = inst['eq5_terms']['values'][:2]
    order = expected_order(n, a['seed'])
    for rank in (0, 1):
        files = sorted(d.glob(f'x6_indices_rank{rank}_*.json'))
        if not files:
            failures.append(f'{arm}: indices rank {rank} missing')
            continue
        v = X.read(files[-1])
        got = [b[1] for b in v['batches']]
        want = [order[step * 8 + micro * 4 + rank * 2: step * 8 + micro * 4 + rank * 2 + 2]
                for step in range(updates) for micro in range(2)]
        if s4:
            want = want[:2 * stop]
            if not v['stopped_early']:
                failures.append(f'{arm}: S4 did not stop early')
        if got != want:
            failures.append(f'{arm}: rank {rank} data order differs from Random(seed+epoch) ({len(got)} vs {len(want)} batches)')
        rec[f'order_ok_rank{rank}'] = got == want
    if s4:
        for rank in (0, 1):
            items = []
            for f in sorted((d / 's4').glob(f's4_rank{rank}_shard*.pt')):
                items.extend(torch.load(f, weights_only=False))
            rec[f's4_calls_rank{rank}'] = len(items)
            if [i['call'] for i in items] != list(range(2 * stop)):
                failures.append(f'{arm}: S4 shard calls rank {rank}: {len(items)} != {2 * stop}')
    info[arm] = rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['init_maps', 'preflight', 'fits'])
    a = ap.parse_args()
    if a.stage == 'init_maps':
        return init_maps_cuda()
    failures, info = [], {}
    if a.stage == 'preflight':
        ref = X.read(PKG / 'audit/init_maps_cuda.json')
        info['init_maps_cuda'] = ref
        if not ref['t1o_seed42_equal_recomputed'] or len({ref['42'], ref['43'], ref['44']}) != 3:
            failures.append('init maps: T1o seed-42 maps differ from recomputation, or seeds collide')
        for arm in X.ARMS:
            check_fit(arm, True, failures, info)
        s1 = PKG / 'validation_s1/s1_spectra.json'
        if s1.is_file():
            v = X.read(s1)
            info['s1'] = dict(examples=v['examples'], positions=v['positions'], interlacing=v['results']['interlacing'],
                              joint_lmax=v['results']['joint_M']['lambda_max'])
            if not v['results']['interlacing']['holds']:
                failures.append('s1: interlacing check false (numerics)')
        else:
            failures.append('s1 preflight output missing')
        cap = PKG / 'validation_s3/capture_summary.json'
        if cap.is_file():
            v = X.read(cap)
            info['s3_capture'] = v
            for p in v['pairing']:
                if p['target_rel_err'] > 2e-2 or p['source_rel_err'] > 2e-2:
                    failures.append(f"s3 pairing contract: {p}")
            if any(t['sequences'] != 2 for t in v['tasks'].values()):
                failures.append('s3 capture preflight task counts')
        else:
            failures.append('s3 capture preflight missing')
        ev = PKG / 'validation_s3/s3_errors.json'
        if ev.is_file():
            v = X.read(ev)
            info['s3_eval'] = {k: {s: (f['splits'][s]['per_stream_mean'], f['splits'][s]['fused']) for s in f['splits']}
                               for k, f in v['fits'].items()}
            for k, f in v['fits'].items():
                for s, r in f['splits'].items():
                    if not (math.isfinite(r['per_stream_mean']) and math.isfinite(r['fused'])):
                        failures.append(f's3 eval non-finite {k} {s}')
        else:
            failures.append('s3 eval preflight missing')
    else:
        for arm in X.ARMS:
            d = X.run_dir(arm)
            if (d / 'summary.json').is_file() or (X.ARMS[arm]['s4'] and (d / 's4').is_dir()):
                check_fit(arm, False, failures, info)
            else:
                info[arm] = 'not present'
    out = dict(stage=a.stage, passed=not failures, failures=failures, info=info)
    X.write(PKG / 'audit' / f'{a.stage}_audit.json', out)
    print('AUDIT', a.stage, 'PASSED' if not failures else 'FAILED', failures)


if __name__ == '__main__':
    main()
