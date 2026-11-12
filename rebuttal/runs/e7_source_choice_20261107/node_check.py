#!/usr/bin/env python3
"""Node-side readiness check run by every E7 job right after bundle extraction, UNDER the extraction lock, with retries.
CPU only; reads, writes nothing.

  python node_check.py --role {stage,generate,capture,align,fit,proxy,eval} [--pair T3|T5]

all        : pinned paper files (common_e7.PINS), this package's T5 config / frozen cohort present.
generate   : Llama-3.2-3B target = the paper's T3 pins (config + shards) and the staging receipt; vLLM 0.28.0+cu129,
             torch 2.13.0+cu129, transformers 5.16.1.
capture/align/fit/proxy/eval : + the pair's source model and source drafter hashes (data/reference/expected_model_hashes.json
             = node_stage expected hashes); for T3 the Llama-3.2-3B and Llama-3.1-8B tokenizers have identical vocabularies
             (the paper's 'identical_ids' contract, also asserted by the unchanged capture); capture: >= 600 GB free.
"""
import argparse
import importlib.metadata
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402

VERSIONS = {'torch': '2.13.0+cu129', 'transformers': '5.16.1'}


def models(prefixes):
    for key, want in E.read(HERE / 'data/reference/expected_model_hashes.json')['hashes'].items():
        if key.startswith(prefixes):
            assert E.sha(E.ROOT / 'model_staging' / key) == want, key


def check(role, pair):
    E.verify_pins()
    assert (HERE / 'data/configs/T5.json').is_file() and (HERE / 'data/frozen/math_train.json').is_file()
    if role == 'stage':
        return
    for name, want in VERSIONS.items():
        assert importlib.metadata.version(name) == want, (name, importlib.metadata.version(name))
    models(('phase2_llama/llama3-target/',))
    assert (E.ROOT / 'model_staging/e7_llama3b_stage_receipt.json').is_file() or \
        all((E.ROOT / E.LLAMA3B / f).is_file() for f in ('tokenizer.json', 'tokenizer_config.json', 'generation_config.json')), \
        'Llama-3.2-3B tokenizer/generation files missing (stage_llama3b.py)'
    if role == 'generate':
        assert importlib.metadata.version('vllm') == '0.28.0+cu129'
        return
    pairs = [pair] if pair else E.PAIRS
    for p in pairs:
        if p == 'T6':   # Amendment A3: Qwen3-8B source + drafter pins from configs/T2.json; tokenizer files = Qwen3-4B's (memo reuse)
            for rel, want in E.read(HERE / 'data/configs/T6_provenance.json')['model_pins_from_T2'].items():
                path = Path(rel) if rel.startswith('/') else E.ROOT / rel
                assert E.sha(path) == want, rel
            for f, want in E.QWEN_TOKENIZER_SHA.items():
                assert E.sha(E.ROOT / 'model_staging/dflash_qwen3_8b/target' / f) == want == E.sha(E.ROOT / 'model_staging/dflash_qwen3_4b/target' / f), f
            continue
        models(('phase2_llama/llama8-source/', 'phase2_llama/llama8-draft/') if p == 'T3' else ('dflash_qwen3_4b/',))
    if 'T3' in pairs and role in ('capture', 'eval'):
        from transformers import AutoTokenizer
        a = AutoTokenizer.from_pretrained(E.ROOT / E.LLAMA3B, local_files_only=True)
        b = AutoTokenizer.from_pretrained(E.ROOT / 'model_staging/phase2_llama/llama8-source', local_files_only=True)
        assert a.get_vocab() == b.get_vocab(), 'T3 identical_ids contract violated'
    if role == 'capture':
        assert shutil.disk_usage(E.NODE_ROOT if Path(E.NODE_ROOT).exists() else '/').free > 600e9, 'less than 600 GB free'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--role', choices=['stage', 'generate', 'capture', 'align', 'fit', 'proxy', 'eval'], required=True)
    ap.add_argument('--pair', choices=E.ALL_PAIRS)
    a = ap.parse_args()
    for attempt in range(4):
        try:
            check(a.role, a.pair)
            print('NODE_CHECK_OK', a.role, a.pair or '', flush=True)
            return
        except (AssertionError, FileNotFoundError, RuntimeError, KeyError) as e:
            if attempt == 3:
                raise
            print('node_check retry', attempt, repr(e)[:300], flush=True)
            time.sleep(20)


if __name__ == '__main__':
    main()
