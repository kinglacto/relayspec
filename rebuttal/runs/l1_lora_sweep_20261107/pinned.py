"""SHA-256 of every reused (unchanged) source file. Wrappers call verify() before running and refuse on
any mismatch. Hashes were taken from the local repository on 2026-11-07 and cross-checked against the
paper's records (E2 evaluation contracts' code map, E2 fit summaries' pins, E2 collection contracts'
artifact pins, five_ba32 validation source_sha256).
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PINNED = {
    # canonical E2 code (paper_expansion_20260919); hashes equal the code map of the 4B placement evaluations
    'experiments/paper_expansion_20260919/fit_lora.py': 'ffda03718e8bf00fb877b7b8b40972d68f43b2d5acc726f1faabaf2ab74fd6a5',
    'experiments/paper_expansion_20260919/evaluate.py': 'ddc05c57591967afa4ae5e38a8746997a2e0c4305cdf4bf59464b717630c5c0f',
    'experiments/paper_expansion_20260919/common.py': '65187d9d9a3777ed43e17f92b115c3e461e0a79e1781f205b3a58ccdf42aca20',
    'experiments/paper_expansion_20260919/collect_missing.py': 'b4284de45e9d9b37778ec49e3438e5c64103fa9e3995805fe70f26e2e71127d5',
    'experiments/paper_expansion_20260919/capture_lora4b.py': '7bf2dae806d1e937c6bda17694ad600096279bd449bf4ccc18b705480d0ff05c',
    'experiments/paper_expansion_20260919/aggregate.py': '69a00fc2aaf4d68d6380ff3fbe83119a98a6637b23cb116a7d1a4c7784bd156b',
    # historical model/objective code imported by fit_lora.load_model (pins in every E2 fit summary)
    'experiments/dflash_auf32_20260912/model.py': '05c2ff574730fda16f1d562dd870820623078022766350daf42229f41d1f0565',
    'experiments/dflash_auf32_20260912/objectives.py': '0e148eebd4b71a0c09aa0d5d9684027c1a5fc41a5fa6e5cc3a4986021d6acde6',
    'experiments/dflash_auf32_20260912/common.py': '7ab8b573c70006aa126e5b4e792fddd529ed1c54527301ce5765d1c8b6c35a09',
    'experiments/dflash_five_ba32_20260912/model.py': '40c7a57d5e31c6f3323a8ecd11f984cc94942a8dc2bcf5132737de3f2d7f5cea',
    'experiments/dflash_five_ba32_20260912/objectives.py': '0e148eebd4b71a0c09aa0d5d9684027c1a5fc41a5fa6e5cc3a4986021d6acde6',
    'experiments/dflash_five_ba32_20260912/common.py': '7ab8b573c70006aa126e5b4e792fddd529ed1c54527301ce5765d1c8b6c35a09',
    'experiments/dflash_five_ba32_20260912/pca.py': 'f558f26df2100e2fa378c9d4fbb29bb1efa04c8a7d3f6d43fa5c4032f17d424c',
    # canonical 4B vLLM pooling capture (artifact pins of the E2 collection contracts)
    'experiments/dflash_lora_pilot_20260906/capture_runtime.py': 'd65f1baa5ff0eaec1a0601e291d2744d916fc83bf4241c026c7e354b5332b131',
    'experiments/dflash_lora_pilot_20260906/sampling.py': '2b8935ff68bbcf1dc14e90d99d1237e3f42e5e96963d67f14d7dfb8888b7ab4a',
    'experiments/dflash_transformers_20260912/upstream/dflash/model.py': 'f55b7fe0a4c0b3073e0f9cdce547cce29f4b8e2168c4d2818760007c43b7651e',
    'experiments/dflash_lora_objective_20260907/upstream/SpecForge/specforge/modeling/draft/dflash.py': '97af112a6ecf66d4b397aae77f0f97c08a49759c6305a4c70577a4f78b45ca90',
    'experiments/dflash_lora_objective_20260907/upstream/SpecForge/specforge/algorithms/common/dflash_family_model.py': '92cee15b55df6a8081558cae1f03f3f98257d85227a76ec8aa52bacd79ad2491',
    # preserved E2 token sequences of the records E2 reused from the original cohort (verified 2026-09-25,
    # experiments/eagle_repeats_20260925/audit/token_bundle_audit.json)
    'experiments/eagle_repeats_20260925/tokens/math_reused.json.gz': '03945c564df42dd713830ffcb055d294c9a095771e134c0f285df091fa6053f6',
    'experiments/eagle_repeats_20260925/tokens/kicad_reused.json.gz': '2f3c832fc0722f866265ba07e96c0d8be1f37c126bc87635b9af03ac488c48cf',
    'experiments/eagle_repeats_20260925/tokens/nanocoder_reused.json.gz': 'ec7d2ebf004a0caa7099baf141d1b8f7a6629359592a36a24becb15dd35e57e4',
}
GROUPS = {
    'fit': ['fit_lora.py', 'paper_expansion_20260919/common.py', 'auf32', 'dflash_five_ba32_20260912/model.py', 'dflash_five_ba32_20260912/objectives.py',
            'dflash_five_ba32_20260912/common.py', 'SpecForge'],
    'eval': ['evaluate.py', 'paper_expansion_20260919/common.py', 'transformers_20260912'],
    'generate': ['collect_missing.py', 'capture_lora4b.py', 'paper_expansion_20260919/common.py', 'evaluate.py',
                 'capture_runtime.py', 'sampling.py', 'transformers_20260912'],
    'capture': ['capture_lora4b.py', 'paper_expansion_20260919/common.py', 'evaluate.py', 'capture_runtime.py',
                'sampling.py', 'transformers_20260912', 'tokens/'],
    'pca': ['dflash_five_ba32_20260912/pca.py', 'dflash_five_ba32_20260912/common.py'],
    'aggregate': ['aggregate.py', 'paper_expansion_20260919/common.py'],
}


def _sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''):
            h.update(c)
    return h.hexdigest()


def verify(group=None):
    """Raise unless every pinned file of the group (all files if None) has its recorded SHA-256."""
    names = [k for k in PINNED if group is None or any(t in k for t in GROUPS[group])]
    assert names, group
    bad = {k: _sha(ROOT / k) for k in names if _sha(ROOT / k) != PINNED[k]}
    if bad:
        raise RuntimeError(f'Pinned source changed: {bad}')
    return {k: PINNED[k] for k in names}


if __name__ == '__main__':
    print(len(verify()), 'pinned files verified')
