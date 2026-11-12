#!/usr/bin/env python3
"""Read-only observer of a running fit (CPU, same job, background): copies the maps of the paper's own resume.pt when it
holds update 256 or 512 (fit_cross saves resume.pt every 128 updates, atomically by rename), for the pre-registered
early proxies (README 2.4). Never writes into the fit folder; never signals the fit.

  snapshot_watch.py --pair {T3,T5} [--preflight]     (exits when both snapshots exist, the fit completes, or 3 h pass)
Output: proxy_snapshots/<run_id>/step<k>.pt = {'W': maps [5, ds, dt] FP32, 'step', 'contract', 'history', 'resume_mtime'};
        proxy_snapshots/<run_id>/watch_report.json.
"""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--pair', choices=E.ALL_PAIRS, required=True); ap.add_argument('--preflight', action='store_true')
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    run = E.run_id(a.pair)
    fit = HERE / ('preflight' if a.preflight else 'fits') / run
    out = HERE / 'proxy_snapshots' / (run + ('_preflight' if a.preflight else ''))
    out.mkdir(parents=True, exist_ok=True)
    wanted = {2} if a.preflight else set(E.PROXY_STEPS)
    seen, events, last, t0 = {}, [], None, time.time()
    while time.time() - t0 < 3 * 3600:
        res = fit / 'resume.pt'
        if res.exists() and res.stat().st_mtime != last:
            last = res.stat().st_mtime
            try:
                st = torch.load(res, weights_only=False, map_location='cpu', mmap=True)
                k = int(st['step'])
                events.append(dict(step=k, t=time.time() - t0))
                if k in wanted and k not in seen:
                    torch.save(dict(W=st['model']['interface.W'].clone(), step=k, contract=st['contract'], history=st['history'], resume_mtime=last),
                               out / f'step{k}.pt')
                    seen[k] = E.sha(out / f'step{k}.pt')
            except Exception as e:   # a torn read cannot happen with rename, but never crash the job
                events.append(dict(error=repr(e)[:200], t=time.time() - t0))
        if wanted <= set(seen) or (fit / 'summary.json').exists():
            break
        time.sleep(2)
    E.write(out / 'watch_report.json', dict(run=run, wanted=sorted(wanted), captured=seen, missing=sorted(wanted - set(seen)), events=events,
                                            job=os.environ.get('SLURM_JOB_ID')))
    print('SNAPSHOT_WATCH_DONE', run, sorted(seen), 'missing', sorted(wanted - set(seen)), flush=True)


if __name__ == '__main__':
    main()
