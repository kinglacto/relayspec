"""SHA-256 of every reused (unchanged) source file. Wrappers call verify(group) before running and refuse on any
mismatch. Hashes taken from the local repository on 2026-11-07; identical to the pins of the L1 package
(rebuttal/runs/l1_lora_sweep_20261107/pinned.py) and to the paper's records (E2 evaluation code maps, E2 fit summary
pins, E2 collection contract artifact pins), plus the three paper scripts this package additionally runs unchanged
(prepare_prompt_pools.py, bind_selected.py) and the evaluator's stop-token helper.
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PINNED = {
    'experiments/paper_expansion_20260919/fit_lora.py': 'ffda03718e8bf00fb877b7b8b40972d68f43b2d5acc726f1faabaf2ab74fd6a5',
    'experiments/paper_expansion_20260919/evaluate.py': 'ddc05c57591967afa4ae5e38a8746997a2e0c4305cdf4bf59464b717630c5c0f',
    'experiments/paper_expansion_20260919/common.py': '65187d9d9a3777ed43e17f92b115c3e461e0a79e1781f205b3a58ccdf42aca20',
    'experiments/paper_expansion_20260919/collect_missing.py': 'b4284de45e9d9b37778ec49e3438e5c64103fa9e3995805fe70f26e2e71127d5',
    'experiments/paper_expansion_20260919/capture_lora4b.py': '7bf2dae806d1e937c6bda17694ad600096279bd449bf4ccc18b705480d0ff05c',
    'experiments/paper_expansion_20260919/aggregate.py': '69a00fc2aaf4d68d6380ff3fbe83119a98a6637b23cb116a7d1a4c7784bd156b',
    'experiments/paper_expansion_20260919/prepare_prompt_pools.py': 'e4a484a42e3a4e9a6a2853980f8d9cb48f8984faeb8609644a139148962490f3',
    'experiments/paper_expansion_20260919/bind_selected.py': 'fa9cbbbcda56568e842c1b89a01e727cb7d1fe554a2e18ce1f9288ad0643b280',
    'experiments/dflash_auf32_20260912/model.py': '05c2ff574730fda16f1d562dd870820623078022766350daf42229f41d1f0565',
    'experiments/dflash_auf32_20260912/objectives.py': '0e148eebd4b71a0c09aa0d5d9684027c1a5fc41a5fa6e5cc3a4986021d6acde6',
    'experiments/dflash_auf32_20260912/common.py': '7ab8b573c70006aa126e5b4e792fddd529ed1c54527301ce5765d1c8b6c35a09',
    'experiments/dflash_lora_pilot_20260906/capture_runtime.py': 'd65f1baa5ff0eaec1a0601e291d2744d916fc83bf4241c026c7e354b5332b131',
    'experiments/dflash_lora_pilot_20260906/sampling.py': '2b8935ff68bbcf1dc14e90d99d1237e3f42e5e96963d67f14d7dfb8888b7ab4a',
    'experiments/dflash_transformers_20260912/upstream/dflash/model.py': 'f55b7fe0a4c0b3073e0f9cdce547cce29f4b8e2168c4d2818760007c43b7651e',
    'experiments/dflash_transformers_20260912/upstream/dflash/benchmark.py': 'd19d3c1688768e13783150ce23178fcf2ed4c94d9ad7960e96f50c99d8a9d48f',
    'experiments/dflash_lora_objective_20260907/upstream/SpecForge/specforge/modeling/draft/dflash.py': '97af112a6ecf66d4b397aae77f0f97c08a49759c6305a4c70577a4f78b45ca90',
    'experiments/dflash_lora_objective_20260907/upstream/SpecForge/specforge/algorithms/common/dflash_family_model.py': '92cee15b55df6a8081558cae1f03f3f98257d85227a76ec8aa52bacd79ad2491',
    # Qwen3-8B LoRA-target setup (headroom base runs of the two 8B targets; eval/warmup = the paper contracts' eval_sha/warmup_sha)
    'experiments/dflash_ready_20260913/setup/qwen8b.json': '8236139522c5e81691204d36d2bba4e8f0019b7c1e05115ba48364ee366ba981',
    'experiments/dflash_ready_20260913/setup/qwen8b_data/math_eval.json': '1b829091ddca612b55e8898bc6f980d2b7b2cd220957e4c82a2f0a26757379f0',
    'experiments/dflash_ready_20260913/setup/qwen8b_data/math_train.json': '9d3306b7c4f906c4bd1b7ee2b9736b4a1d7fcdb6db777b2bb52284b5776bf404',
    'experiments/dflash_ready_20260913/setup/qwen8b_data/codealpaca_eval.json': '05b1d15630b7e8dbb59734b1e5bd8d0d85e945bc4c0aa7a73a5596a48d6bffc8',
    'experiments/dflash_ready_20260913/setup/qwen8b_data/codealpaca_train.json': '7b5afa4e66b52c73adcbe5bb610ba15dde5b05e32635d0520bd9217d18b5ccd5',
}
GROUPS = {
    'prompts': ['prepare_prompt_pools.py', 'paper_expansion_20260919/common.py'],
    'generate': ['collect_missing.py', 'capture_lora4b.py', 'paper_expansion_20260919/common.py', 'evaluate.py',
                 'capture_runtime.py', 'sampling.py', 'upstream/dflash/model.py'],
    'bind': ['bind_selected.py', 'paper_expansion_20260919/common.py', 'evaluate.py'],
    'fit': ['fit_lora.py', 'paper_expansion_20260919/common.py', 'dflash_auf32_20260912/', 'SpecForge'],
    'eval': ['evaluate.py', 'paper_expansion_20260919/common.py', 'upstream/dflash/', 'qwen8b'],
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
