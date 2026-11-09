"""W2E (UbxB W2, reverse-pair mixed-fit table): the E3b T2 (Qwen3-4B <- Qwen3-8B) mixed checkpoint on the ORIGINAL
Tables 3/4 MATH and GSM8K prompts (canonical evaluator, as the paper's T2 cells) and on the ORIGINAL CodeAlpaca prompts
(the paper's T2/T4 matched harness), mapped x3 timing passes and native x3, on node09 (where E3b ran). No fitting.
Reuses E3's pins and its byte-identical copies of the matched CodeAlpaca files."""
import json, os, sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
REL = 'rebuttal/runs/w2e_t2_mixed_original_20261109'
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'rebuttal/runs/e3_t4_mixed_20261107'))
import common_e3 as E3  # noqa: E402
BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/w2e/code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs/w2e'
CKPT = 'rebuttal/runs/e3b_t2_mixed_20261107/fits/T2_subsetmixed_20261107_fivew/export/overrides.safetensors'
CKPT_SHA = '9943bdfa35d9cc92ce0e0d5d2f73defd8a1bb8d2fdf5670f12d1edb56f286e66'   # E3b validation/export_release.json


def guard():
    if json.loads((PKG / 'execution_policy.json').read_text()).get('w2e_eval_authorized') is not True:
        raise RuntimeError('w2e_eval_authorized is false')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('W2E needs a recorded Slurm allocation')


def check_checkpoint(path):
    if path is None:
        return
    if str(path).endswith(CKPT) is False or E3.sha(path) != CKPT_SHA:
        raise RuntimeError(f'{path}: not the E3b mixed export, or its sha256 differs')
