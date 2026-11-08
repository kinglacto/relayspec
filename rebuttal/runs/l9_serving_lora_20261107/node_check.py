#!/usr/bin/env python3
"""Node-side readiness check run by every L9 job right after bundle extraction, UNDER the extraction lock, with
retries (a concurrent re-extraction briefly removes files). CPU only; reads, writes nothing (prints one line).

  python node_check.py --role {bind,serve,micro} [--bankset dry|main]

all    : pinned paper serving files (common_l9.PAPER_FILES) and this package's paper setup copies.
bind   : staged 4B drafter (model.safetensors, config.json) hashes = node_stage expected_model_hashes; for --bankset main
         the L1 package folder with fits/ and fits_index/ exists on the node.
serve  : + 4B target files and the three target LoRA adapter folders have the hashes every paper 4B evaluation contract
         recorded (data/reference/adapter_pins.json = L1 stage_assets.ADAPTERS, extracted by stage_reference.py); the job's Python reports
         vLLM 0.28.0+cu129 / torch 2.13.0+cu129 / transformers 5.16.1 and has fastapi, uvicorn and aiohttp; the installed
         vLLM sources have the sha256 of the paper's runtime snapshot (common_l9.VLLM_SOURCES).
micro  : bind + vLLM version/sources.
"""
import argparse
import ast
import importlib.metadata
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l9 as C  # noqa: E402

EXPECTED = PKG / 'data/reference/expected_4b_model_hashes.json'      # copy of node_stage expected_model_hashes (4B entries)
ADAPTER_PINS = PKG / 'data/reference/adapter_pins.json'              # copy of L1 stage_assets.ADAPTERS (paper contract hashes)
L1_STAGE = C.ROOT / 'rebuttal/runs/l1_lora_sweep_20261107/stage_assets.py'   # local source of ADAPTER_PINS (stage_reference)


L1_STAGE_SHA = '64da6a2439f7a116ee9b7ac3e0dca37e600780c9453ced1689d1f449250ae6b5'


def l1_adapters():
    """The ADAPTERS literal of L1's pinned stage_assets.py, evaluated with no builtins except dict (never imported)."""
    assert C.sha(L1_STAGE) == L1_STAGE_SHA, 'L1 stage_assets.py changed'
    tree = ast.parse(L1_STAGE.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'ADAPTERS' for t in node.targets):
            return eval(compile(ast.Expression(node.value), str(L1_STAGE), 'eval'), {'__builtins__': {}}, {'dict': dict})
    raise RuntimeError('ADAPTERS not found in L1 stage_assets.py')


def models(prefixes):
    exp = C.read(EXPECTED)['hashes']
    for key, want in exp.items():
        if key.startswith(prefixes):
            got = C.sha(C.ROOT / 'model_staging' / key)
            assert got == want, key


def software():
    for name, want in C.VERSIONS.items():
        assert importlib.metadata.version(name) == want, (name, importlib.metadata.version(name))
    import vllm
    root = Path(vllm.__file__).resolve().parent
    for rel, want in C.VLLM_SOURCES.items():
        assert C.sha(root / rel) == want, rel


def check(role, bankset):
    C.verify_pins()
    for rel, want in C.SETUP_FILES.items():
        assert C.sha(PKG / 'data/paper_setup' / rel) == want, rel
    models(('dflash_qwen3_4b/draft/',))
    if role == 'bind' and bankset == 'main':
        assert (C.L1 / 'fits').is_dir() and (C.L1 / 'fits_index').is_dir(), 'L1 final fits not on this node'
    if role in ('serve', 'micro'):
        software()
    if role == 'serve':
        models(('dflash_qwen3_4b/target/',))
        assert (C.ROOT / 'model_staging/l1_stage_receipt.json').is_file()
        for rel, files in C.read(ADAPTER_PINS)['adapters'].items():
            for name, want in files.items():
                assert C.sha(C.ROOT / rel / name) == want, (rel, name)
        for mod in ('fastapi', 'uvicorn', 'aiohttp'):
            importlib.metadata.version(mod)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--role', choices=['bind', 'serve', 'micro'], required=True)
    ap.add_argument('--bankset', choices=['dry', 'main'])
    a = ap.parse_args()
    for attempt in range(4):
        try:
            check(a.role, a.bankset)
            print('NODE_CHECK_OK', a.role, a.bankset or '', flush=True)
            return
        except (AssertionError, FileNotFoundError, RuntimeError, KeyError) as e:
            if attempt == 3:
                raise
            print('node_check retry', attempt, repr(e)[:300], flush=True)
            time.sleep(20)


if __name__ == '__main__':
    main()
