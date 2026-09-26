#!/usr/bin/env python3
"""Thin wrapper: run the UNCHANGED Table-1 temperature-1 evaluator on the domain-pairing cohorts.

Runner selection (exactly the runners that produced the Table 1 T=1 column):
  T1/T2 any method, T4 native : experiments/paper_expansion_20260919/evaluate.py  (imported; main() as is)
  T4 mapped (sampled bridge)  : experiments/paper_expansion_20260919/validation/ops/evaluate_t4_sampled.py
                                (loaded as is; it exec's evaluate.py with its three audited source
                                replacements: sampled-T4 assertion, retokenized point-mass proposal
                                bridge validation/ops/t4_sampled_bridge.py, contract hashes of both files)
Only four module-level names of the runner are rebound before main() runs, as in
experiments/fresh_cohort_20260925/fresh_eval.py:
  resolve_case     -> canonical case of (--pair, task) with 'eval' set to cohort_selection.json[pair][cohort]
                      (target, drafts, layers, tokenizer, source model and warmup file stay canonical;
                      for the LiveCodeBench cohort and the Qwen Chat cohort the eval file IS the canonical one)
  HERE             -> this folder: outputs preflight_eval/<key>/part0.json, evaluations/<key>/part0.json,
                      releases validation/eval_<key>_release.json.  For the sampled-T4 runner, HERE also
                      locates validation/ops/{evaluate_t4_sampled,t4_sampled_bridge}.py: these are symlinks
                      to the paper_expansion files, so the recorded hashes and the loaded bridge are identical
                      to Table 1 (t4_sampled_bridge.py resolves its own ROOT through the symlink).
  execution_guard  -> this folder's execution_policy.json (+ Slurm allocation check)
  source_hashes    -> canonical hashes plus the sha256 of this wrapper and of cohort_selection.json
Decoding is therefore Table-1 T=1: BF16/SDPA, temperature 1, top-p 1, top-k 0, torch.manual_seed(0) reset
before every prompt (same across fits and methods), 2,048-token cap, two 64-token warmups from the canonical
warmup file, CUDA-synchronized timer around generation only, source E/H facade for mapped arms.

Usage: the canonical CLI with --task replaced by --cohort {lcb,chat,codealpaca}; --pair and --temperature 1
are required, e.g.
  temp1_eval.py --cohort codealpaca --pair T1 --method mapped --checkpoint <ckpt> --temperature 1 --timing-pass 0 [--preflight]
"""
import hashlib, importlib.util, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPANSION = ROOT / 'experiments/paper_expansion_20260919'
NAME = HERE.name
TASK = {'lcb': 'code', 'chat': 'chat', 'codealpaca': 'code'}
COHORT = json.loads((HERE / 'cohort_selection.json').read_text())


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _take(argv, flag, remove=False):
    if argv.count(flag) != 1:
        raise SystemExit(f'{flag} must be given exactly once')
    i = argv.index(flag); v = argv[i + 1]
    if remove: del argv[i:i + 2]
    return v


def prepare(argv):
    """Parse the wrapper flags, set sys.argv for the canonical parser and return the rebound runner globals."""
    argv = list(argv)
    if '--task' in argv or '--domain' in argv or '--preflight-case' in argv:
        raise SystemExit('use --cohort; --task/--domain/--preflight-case are set by the wrapper or not allowed')
    cohort = _take(argv, '--cohort', remove=True)
    if cohort not in TASK: raise SystemExit(f'--cohort must be one of {sorted(TASK)}')
    pair, method = _take(argv, '--pair'), _take(argv, '--method')
    if pair not in COHORT: raise SystemExit('--pair must be T1, T2 or T4')
    if float(_take(argv, '--temperature')) != 1.0: raise SystemExit('this package is temperature-1 only')
    sys.argv = [sys.argv[0]] + argv + ['--task', TASK[cohort]]
    expected = COHORT[pair][cohort]

    sys.path.insert(0, str(EXPANSION))
    if pair == 'T4' and method == 'mapped':
        spec = importlib.util.spec_from_file_location('evaluate_t4_sampled', EXPANSION / 'validation/ops/evaluate_t4_sampled.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        runner = module.namespace  # globals of the patched canonical evaluator (it records both ops-file hashes itself)
    else:
        import evaluate as canonical  # noqa: E402  (performs `from common import *`)
        runner = vars(canonical)
    canonical_case, canonical_hashes = runner['resolve_case'], runner['source_hashes']

    def resolve_case(a):
        case = canonical_case(a)
        if case['eval'] != expected:
            assert expected.startswith(f'experiments/{NAME}/data/'), (case['eval'], expected)
            case['eval'] = expected
        return case

    def execution_guard(preflight=False):
        policy = json.loads((HERE / 'execution_policy.json').read_text())
        key = 'evaluation_preflight_authorized' if preflight else 'evaluation_authorized'
        if not policy.get(key, False):
            raise RuntimeError(f'{key} is false in {NAME}/execution_policy.json; not released')
        if not os.environ.get('SLURM_JOB_ID'):
            raise RuntimeError('GPU work requires a recorded Slurm allocation.')

    def source_hashes():
        return dict(canonical_hashes(), **{f'{NAME}/temp1_eval.py': _sha(__file__),
                                           f'{NAME}/cohort_selection.json': _sha(HERE / 'cohort_selection.json')})

    runner.update(resolve_case=resolve_case, HERE=HERE, execution_guard=execution_guard, source_hashes=source_hashes)
    return runner


def main():
    prepare(sys.argv[1:])['main']()


if __name__ == '__main__':
    main()
