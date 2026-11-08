#!/usr/bin/env python3
"""Bind L4/L5 to L1's pre-registered outcomes (CPU, local). Writes validation/l1_binding.json.

  python3 bind_l1.py --stage lr            after L1 gate G7: L1's select_lr.py wrote
                                           rebuttal/runs/l1_lora_sweep_20261107/selection.json
  python3 bind_l1.py --stage checkpoints   after L1 gate G8: L1's audit_evals.py --stage test wrote
                                           rebuttal/runs/l1_lora_sweep_20261107/validation/test_plan.json

lr:          the dev-selected LR of maps_full, body_r128 (and the O1 kinds maps_r128, body_r11) for each target, read
             verbatim from L1's selection.json ('chosen'); L4 trains every size N with that LR. A kind with no selected
             configuration in L1 (all LRs diverged) has no L4 cells; this is reported, not replaced.
checkpoints: for L5, the two L1 checkpoints of maps_full and body_r128 at the selected LR -- subset 43 (L1's sweep
             fit at that LR) and subset 44 (L1's final fit) -- with the export SHA-256 that L1's independent export
             audit recorded (test_plan.json 'export_sha256'); and, for the aggregate, L1's test keys (the N = 4,096
             point of L4, the on-task diagonal of L5, and L1's same-campaign native passes).
Paths on node08: /tmp/yashas.kotre/spec_decode/rebuttal/runs/l1_lora_sweep_20261107/fits/<run>/export/model.safetensors
(visible read-only from the login node as /scratch/node08/yashas.kotre/spec_decode/...).
"""
import argparse
import datetime
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l45 import (L1, L1_REL, DOMAINS, PRIMARY, O1, L5_KINDS, LRS, l1_run, read, sha, write, verify_l1)  # noqa: E402

OUT = PKG / 'validation/l1_binding.json'


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def bind_lr():
    verify_l1()
    sel_path = L1 / 'selection.json'
    if not sel_path.exists():
        raise SystemExit(f'{sel_path} missing: L1 gate G7 (select_lr.py) has not run')
    sel = read(sel_path); chosen = sel['chosen']
    lr = {}
    for k in PRIMARY + O1:
        lr[k] = {}
        for d in DOMAINS:
            tag = chosen.get(k, {}).get(d)
            assert tag is None or tag in LRS, (k, d, tag)
            lr[k][d] = tag
    out = read(OUT) if OUT.exists() else {}
    if out.get('l1_selection_sha256') and out['l1_selection_sha256'] != sha(sel_path):
        raise SystemExit('L1 selection.json changed after it was bound; refuse (investigate before re-binding)')
    out.update(l1_selection=f'{L1_REL}/selection.json', l1_selection_sha256=sha(sel_path), l1_tie_band=sel['tie_band'],
               lr=lr, l1_chosen_all=chosen, bound_lr_at=now())
    write(OUT, out)
    for k in PRIMARY + O1:
        print(f'{k:<10}', ' '.join(f'{d}:{lr[k][d]}' for d in DOMAINS))
    missing = [(k, d) for k in PRIMARY for d in DOMAINS if not lr[k][d]]
    print('BOUND_LR', 'no selected configuration for', missing if missing else 'none')


def bind_checkpoints():
    verify_l1()
    out = read(OUT) if OUT.exists() else {}
    if 'lr' not in out:
        raise SystemExit('bind the LRs first (--stage lr)')
    assert out['l1_selection_sha256'] == sha(L1 / 'selection.json'), 'L1 selection.json changed after binding'
    plan_path = L1 / 'validation/test_plan.json'
    if not plan_path.exists():
        raise SystemExit(f'{plan_path} missing: L1 gate G8 (audit_evals.py --stage test) has not run')
    plan = read(plan_path)
    l5, keys = {}, {}
    for d in DOMAINS:
        keys[d] = dict(native=[plan[f'native_{d}_p{p}']['keys'][0] for p in (0, 1, 2)], arms={})
        for k in PRIMARY + O1:
            tag = out['lr'][k][d]
            if not tag:
                continue
            for s in (43, 44):
                rid = l1_run(d, s, k, tag); p = plan.get(rid, {})
                entry = dict(run=rid, lr=tag, subset=s, keys=p.get('keys'), passes=p.get('passes'),
                             export_sha256=p.get('export_sha256'), skipped=p.get('skipped'))
                keys[d]['arms'].setdefault(k, {})[str(s)] = entry
                if k in L5_KINDS:
                    l5.setdefault(d, {}).setdefault(k, {})[str(s)] = dict(
                        run=rid, lr=tag, checkpoint=f'{L1_REL}/fits/{rid}/export/model.safetensors',
                        export_sha256=p.get('export_sha256'), available=bool(p.get('export_sha256')))
    out.update(l1_test_plan=f'{L1_REL}/validation/test_plan.json', l1_test_plan_sha256=sha(plan_path), l5=l5,
               l1_test_keys=keys, bound_checkpoints_at=now())
    write(OUT, out)
    for d in DOMAINS:
        for k in L5_KINDS:
            for s, e in l5.get(d, {}).get(k, {}).items():
                print(f'{d:<10} {k:<10} subset {s}: {e["run"]} {(e["export_sha256"] or "MISSING")[:12]}')
    print('BOUND_CHECKPOINTS')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['lr', 'checkpoints'], required=True)
    a = ap.parse_args()
    bind_lr() if a.stage == 'lr' else bind_checkpoints()


if __name__ == '__main__':
    main()
