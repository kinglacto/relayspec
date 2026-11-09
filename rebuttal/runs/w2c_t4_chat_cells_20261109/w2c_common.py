"""W2C (UbxB W2, the 'Dependence on the fitting domain' table): the two missing evaluation cells of the cross-family pair
T4 (Llama3.1-8B <- Qwen3-4B) on the ORIGINAL Tables 3/4 Chat prompts, with the paper's EXISTING checkpoints:
  * Chat fits (3 matched-domain seeds) on the Table 4 Chat cohort  -> canonical evaluator (as Table 4)
  * NuminaMath fits (subsets 43, 44) on the Table 3 Chat cohort     -> the paper's T4 matched harness (as Table 3)
plus one native pass per cohort in the same campaign. No fitting. Reuses E3's pins and frozen-file copies."""
import os, sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
REL = 'rebuttal/runs/w2c_t4_chat_cells_20261109'
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'rebuttal/runs/e3_t4_mixed_20261107'))
import common_e3 as E3  # noqa: E402

BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/w2c/code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs/w2c'
B = '/home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments'
CHAT_FITS = {s: f"{B}/{'dflash_matched_domain_t2_t4_20260923' if s == 20260922 else 'dflash_matched_domain_seed_extension_t2_t4_20260924'}/fits/T4_subsetmatched_chat_{s}_fivew/export/overrides.safetensors"
             for s in (20260922, 20260923, 20260924)}
NUMINA_FITS = {s: f'{B}/paper_expansion_20260919/fits/T4_subset{s}_fivew/export/overrides.safetensors' for s in (43, 44)}
SHA = {p: h for h, p in (l.split() for l in (PKG / 'checkpoints.txt').read_text().splitlines())}   # = E2a checkpoint_sha256.txt
assert set(SHA) == set(CHAT_FITS.values()) | set(NUMINA_FITS.values()), 'checkpoint list mismatch'


def guard():
    pol = E3.read(PKG / 'execution_policy.json') if hasattr(E3, 'read') else __import__('json').loads((PKG / 'execution_policy.json').read_text())
    if pol.get('w2c_eval_authorized') is not True:
        raise RuntimeError('w2c_eval_authorized is false')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('W2C needs a recorded Slurm allocation')


def check_checkpoint(path):
    if path is None:
        return
    if str(path) not in SHA or E3.sha(path) != SHA[str(path)]:
        raise RuntimeError(f'{path}: not one of the five W2C checkpoints, or its sha256 differs')
