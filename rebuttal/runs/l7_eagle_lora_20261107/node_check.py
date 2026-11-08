#!/usr/bin/env python3
"""Node-side prerequisite check, run by every L7 job right after bundle extraction and UNDER the extraction lock, with
retries (a concurrent re-extraction briefly removes files). Main venv, CPU only; reads, writes nothing.

  python rebuttal/runs/l7_eagle_lora_20261107/node_check.py --role {stage,sources,capture,train,eval,export} [--domain d]

stage   : the pinned EAGLE setup script/config/compat tree; the original wheels have their pinned sha256.
sources : L1's subset-43 node manifest carries L1's audited S1 contract.
capture : pinned capture sources; staged sources exist (128 shards) and the stage receipt exists.
train/eval : pinned trainer/evaluator sources and compat tree; stage receipt; EAGLE-3 weights, prompt files and gate ids
          have their pinned sha256; the EAGLE venv reports the pinned versions (checked once by the stage receipt).
export  : L1's export_index.py has its pinned sha256 (imported read-only by the CPU export audit).
"""
import argparse
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l7 as C  # noqa: E402

GROUP = {'stage': 'stage', 'capture': 'capture', 'train': 'train', 'eval': 'eval'}


def check(role, domain):
    if role in GROUP:
        C.verify_pins(GROUP[role])
    if role == 'stage':
        for name, want in C.WHEEL_SHA.items():
            assert C.sha(Path(C.WHEELS) / name) == want, name
    if role == 'sources':
        m = C.read(C.L1 / f'manifests/4b_{domain}_subset{C.SUBSET}.json')
        assert m['contract'] == C.L1_MANIFEST[domain] == C.digest({k: v for k, v in m.items() if k != 'contract'})
    if role in ('capture', 'train', 'eval'):
        r = C.read(PKG / 'stage/l7_stage_receipt.json')
        assert r['compat_tree'] == C.COMPAT_TREE_SHA and all(r['venv'][k] == v for k, v in C.EAGLE_VERSIONS.items())
    if role == 'capture':
        assert len(list((PKG / 'sources' / domain).glob('*.pt'))) == 128, f'sources/{domain} incomplete'
    if role in ('train', 'eval'):
        eagle = C.ROOT / C.read(C.READY / 'setup/qwen4b.json')['eagle']
        for f in ('config.json', 'model.safetensors'):
            assert C.sha(eagle / f) == C.EAGLE_FILES[f], f
        for name, want in C.SETUP_FILES.items():
            assert C.sha(C.SETUP / name) == want, name
        assert (C.ROOT / C.EAGLE_PY).exists()
    if role == 'export':
        assert C.sha(C.ROOT / 'rebuttal/runs/l1_lora_sweep_20261107/export_index.py') == \
            '534b3998cc78d5b76e764418ca3e5167f84121c9fe4cc68ac7a21dddcacf59cf'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--role', choices=['stage', 'sources', 'capture', 'train', 'eval', 'export'], required=True)
    ap.add_argument('--domain', choices=C.DOMAINS)
    a = ap.parse_args()
    for attempt in range(4):
        try:
            check(a.role, a.domain); print('NODE_CHECK_OK', a.role, a.domain or ''); return
        except (AssertionError, FileNotFoundError, RuntimeError, KeyError) as e:
            if attempt == 3:
                raise SystemExit(f'node check failed: {e!r}')
            time.sleep(10)


if __name__ == '__main__':
    main()
