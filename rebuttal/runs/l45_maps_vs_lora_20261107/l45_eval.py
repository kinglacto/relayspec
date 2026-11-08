#!/usr/bin/env python3
"""L4/L5 evaluation wrapper: runs the UNCHANGED canonical evaluator experiments/paper_expansion_20260919/evaluate.py
(the code that produced every Table 2 / Table 21 Qwen3-4B LoRA-target cell and L1's evaluations) via its own main().
Same pattern as rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval.py and L1's l1_eval.py.

  python rebuttal/runs/l45_maps_vs_lora_20261107/l45_eval.py --domain <target LoRA> --workload <prompt workload> \
      --method {mapped,native} [--checkpoint <export>/model.safetensors] --temperature 0 --timing-pass P [--preflight]

--domain selects the target LoRA exactly as in the paper (canonical resolve_case: base Qwen3-4B + that adapter, the
target's tokenizer and chat template, the target's warmup prompts, the unadapted DFlash drafter). --workload (consumed
here, not passed on) selects the 128 Table-2 prompts:
  workload == domain  (L4, on-task): the case is the canonical case, unchanged (identical to L1's test case).
  workload != domain  (L5, off-task): only case['eval'] is replaced by the other target's Table-2 prompt file and the
                      case gains 'l5_workload' (marker, like L1's 'l1_split'). Adapter, tokenizer, template, warmup,
                      drafter, cap 2,048, greedy, BF16 SDPA, seed 0 and timer are unchanged. The prompt files store
                      chat messages, which evaluate.py renders with the target's own tokenizer
                      (apply_chat_template, enable_thinking=False); render_offtask.py shows that all six off-task
                      renderings are token-identical to the workload's own Table-2 inputs.
Rebound module-level names only: resolve_case, HERE (this package: evaluations/, preflight_eval/,
validation/eval_<key>_release.json), execution_guard (this package's policy + Slurm check), source_hashes
(canonical hashes + this wrapper). Checkpoints: L4 = this package's fits; L5 = L1's selected final fits; bounded
preflights may use L1's audited fit-preflight exports.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'experiments/paper_expansion_20260919'))
import evaluate as canonical  # noqa: E402
from common import read, sha  # noqa: E402

PKG_REL = 'rebuttal/runs/l45_maps_vs_lora_20261107'
L1_REL = 'rebuttal/runs/l1_lora_sweep_20261107'
DOMAINS = ['math', 'kicad', 'nanocoder']


def eval_file(domain):
    return f'experiments/dflash_auf32_20260912/setup/{domain}_eval.json'


def _pop_workload():
    if '--workload' not in sys.argv:
        raise SystemExit('--workload {math,kicad,nanocoder} is required')
    i = sys.argv.index('--workload'); w = sys.argv[i + 1]; del sys.argv[i:i + 2]
    if w not in DOMAINS:
        raise SystemExit(f'unknown workload {w}')
    d = sys.argv[sys.argv.index('--domain') + 1] if '--domain' in sys.argv else None
    if d not in DOMAINS:
        raise SystemExit('--domain {math,kicad,nanocoder} is required')
    preflight = '--preflight' in sys.argv
    if '--checkpoint' in sys.argv:
        ck = sys.argv[sys.argv.index('--checkpoint') + 1]
        allowed = [f'{PKG_REL}/fits/', f'{L1_REL}/fits/'] + ([f'{L1_REL}/preflight/', f'{PKG_REL}/preflight/'] if preflight else [])
        if not any(ck.startswith(p) for p in allowed) or not ck.endswith('/export/model.safetensors'):
            raise SystemExit(f'checkpoint {ck} is not an L4 fit, an L1 fit or (preflight only) an audited fit-preflight export')
        if w == d and not preflight and not ck.startswith(f'{PKG_REL}/fits/'):
            raise SystemExit('on-task (L4) evaluations use this package\'s fits')
        if w != d and not preflight and not ck.startswith(f'{L1_REL}/fits/'):
            raise SystemExit('off-task (L5) evaluations use L1\'s selected fits')
    for flag in ('--workers', '--worker', '--pair', '--task', '--trace-prompts', '--profile-bridge', '--timing-smoke', '--preflight-case'):
        if flag in sys.argv:
            raise SystemExit(f'{flag} is not used by L4/L5 (one worker, all 128 prompts)')
    return w, d


WORKLOAD, DOMAIN = _pop_workload() if __name__ == '__main__' else (None, None)
_canonical_case = canonical.resolve_case
_canonical_hashes = canonical.source_hashes


def resolve_case(a):
    if a.pair or a.size != '4b' or a.domain not in DOMAINS:
        raise RuntimeError('L4/L5 evaluate the three Qwen3-4B LoRA targets only')
    if a.temperature != 0:
        raise RuntimeError('L4/L5 are greedy (temperature 0)')
    case = _canonical_case(a)
    if WORKLOAD != a.domain:
        case['eval'] = eval_file(WORKLOAD)
        case['l5_workload'] = WORKLOAD
    return case


def execution_guard(preflight=False):
    policy = read(HERE / 'execution_policy.json')
    key = 'eval_preflight_authorized' if preflight else ('eval_l4_authorized' if WORKLOAD == DOMAIN else 'eval_l5_authorized')
    if not policy.get(key, False):
        raise RuntimeError(f'{key} is false in {HERE.name}/execution_policy.json; not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU work requires a recorded Slurm allocation.')


def source_hashes():
    return dict(_canonical_hashes(), **{'l45/l45_eval.py': sha(__file__)})


PINNED = {  # = L1 pinned.py 'eval' group = the code map of every paper 4B evaluation contract
    'experiments/paper_expansion_20260919/evaluate.py': 'ddc05c57591967afa4ae5e38a8746997a2e0c4305cdf4bf59464b717630c5c0f',
    'experiments/paper_expansion_20260919/common.py': '65187d9d9a3777ed43e17f92b115c3e461e0a79e1781f205b3a58ccdf42aca20',
    'experiments/dflash_transformers_20260912/upstream/dflash/model.py': 'f55b7fe0a4c0b3073e0f9cdce547cce29f4b8e2168c4d2818760007c43b7651e',
}


def verify_pins():
    bad = {k: sha(ROOT / k) for k, v in PINNED.items() if sha(ROOT / k) != v}
    if bad:
        raise RuntimeError(f'Pinned evaluator source changed: {bad}')


canonical.resolve_case = resolve_case
canonical.HERE = HERE
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes

if __name__ == '__main__':
    verify_pins()
    canonical.main()
