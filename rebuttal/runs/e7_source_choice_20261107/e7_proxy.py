#!/usr/bin/env python3
"""E7 proxies (CPU, 2 threads; node08 CPU job after both fits). Writes proxy/proxies.json. Pre-registered (README 2.4):

  P1 (primary)   normalized fused-context error of the step-512 maps on PROBE = the first 256 manifest records that
                 updates 1..512 never presented (fit_cross's seed-42 epoch-0 order, order[:4096]); 512 updates = 8.3% of
                 the fit and 4,096 + 256 captured records = 26.6% of the capture.
  P2 (secondary) mean logged training objective (fit_cross progress history) at updates 420, 430, ..., 510.
  Reported       P1 at update 256; the per-stream feature error at 256/512; the final objective (mean of the last 10
                 logs) and the final maps' errors on the same probe (in-sample by then).
Error definitions are the paper's own: the two terms of interfaces.Reconstruction.forward (relative_mse of the per-stream
mapped features vs the source features, and of RMS-normed fused contexts F z vs F y with the source drafter's
hidden_norm gain), aggregated like experiments/dflash_matched_domain_closed_form_20260924/diagnose.py (mean over a
record's positions, then mean over records). Records come from cross_data.pair_record (unchanged).

  e7_proxy.py [--preflight]
"""
import argparse
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402


def probe_indices(count=E.COUNT, step=E.PROXY_STEP, size=E.PROBE):
    order = list(range(count))
    random.Random(42).shuffle(order)          # fit_cross: part=list(range(count)); random.Random(42+epoch).shuffle(part)
    seen = set(order[:8 * step])              # 8 records per update (2 GPUs x 2 microbatches x 2)
    return [i for i in range(count) if i not in seen][:size]


def errors(maps, fusion, gain, eps, records, dt, ds):
    import torch
    sys.path.insert(0, str(E.PHASE2))
    from interfaces import relative_mse
    feat, ctx = [], []
    with torch.no_grad():
        for x, y in records:
            x = x.float().reshape(len(x), 5, dt); y = y.float().reshape(len(y), 5, ds)
            z = torch.einsum('nid,iod->nio', x, maps)                      # Interface.map_features
            norm = lambda v: v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps) * gain   # Reconstruction.norm
            feat.append(float(relative_mse(z, y).mean(-1).mean()))
            ctx.append(float(relative_mse(norm(z.reshape(len(x), 5 * ds) @ fusion.T), norm(y.reshape(len(y), 5 * ds) @ fusion.T)).mean()))
    return dict(feature_error=sum(feat) / len(feat), context_error=sum(ctx) / len(ctx), records=len(records))


def pair_proxies(pair, preflight):
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0, str(E.EXPANSION))
    from cross_data import pair_record
    cfg = E.config(pair)
    dt, ds = cfg['target_width_expected'], cfg['source_width_expected']
    src = E.ROOT / cfg['source_draft']
    w = load_file(str(src / 'model.safetensors'))
    fusion, gain = w['fc.weight'].float(), w['hidden_norm.weight'].float()
    eps = E.read(src / 'config.json')['rms_norm_eps']
    m = E.read(HERE / 'manifests' / f'{pair}_{E.SUBSET}.json')
    assert len(m['items']) == E.COUNT and m['pair'] == pair
    # preflight: the 2-update preflight fit (snapshot at update 2, logs at 1 and 2) and 8 probe records
    steps, primary, window = ((2,), 2, (1, 2)) if preflight else (E.PROXY_STEPS, E.PROXY_STEP, E.LOSS_WINDOW)
    idx = probe_indices()[:8] if preflight else probe_indices()
    records = [pair_record(m['items'][i]) for i in idx]
    run = E.run_id(pair)
    snaps = HERE / 'proxy_snapshots' / (run + ('_preflight' if preflight else ''))
    fit = HERE / ('preflight' if preflight else 'fits') / run
    out = dict(pair=pair, preflight=preflight, probe_manifest_indices=idx, probe_ids_sha256=E.digest([m['items'][i]['id'] for i in idx]))
    for k in steps:
        st = torch.load(snaps / f'step{k}.pt', weights_only=False, map_location='cpu')
        assert st['step'] == k
        out[f'step{k}'] = errors(st['W'].float(), fusion, gain, eps, records, dt, ds)
        out[f'step{k}']['snapshot_sha256'] = E.sha(snaps / f'step{k}.pt')
        if k == primary:
            hist = {h['step']: h['loss'] for h in st['history']}
            out['P2_window_losses'] = {s: hist[s] for s in window}
            out['P2'] = sum(hist[s] for s in window) / len(window)
    out['P1'] = out[f'step{primary}']['context_error']
    summ = E.read(fit / 'summary.json')
    final = torch.load(fit / 'interface.pt', weights_only=True, map_location='cpu')
    out['final'] = errors(final['maps'].float(), fusion, gain, eps, records, dt, ds)
    tail = summ['history'][-10:]
    out['final_objective_last10'] = sum(h['loss'] for h in tail) / len(tail)
    out['fit_seconds'] = summ['training_seconds']
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--preflight', action='store_true'); a = ap.parse_args()
    E.guard('fit_preflight_authorized' if a.preflight else 'proxy_authorized')
    import torch
    torch.set_num_threads(2)
    res = {p: pair_proxies(p, a.preflight) for p in E.PAIRS}
    lo = min(E.PAIRS, key=lambda p: res[p]['P1'])
    res['prediction'] = dict(rule='lower P1 (context error at update 512) -> higher final mapped throughput and acceptance',
                             predicted_winner=lo, by_P2=min(E.PAIRS, key=lambda p: res[p]['P2']),
                             by_step256=None if a.preflight else min(E.PAIRS, key=lambda p: res[p]['step256']['context_error']),
                             by_final_objective=min(E.PAIRS, key=lambda p: res[p]['final_objective_last10']))
    E.write(HERE / 'proxy' / ('proxies_preflight.json' if a.preflight else 'proxies.json'), res)
    print('E7_PROXY_DONE', res['prediction'])


if __name__ == '__main__':
    main()
