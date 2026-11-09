#!/usr/bin/env python3
"""T1o extra timing passes (1, 2) on Modal L40S, 2026-11-09 (user-approved: "run the 2 extra passes on modal L40s").

Imports the UNCHANGED T1o wrapper rebuttal/runs/t1_objectives_20261107/t1o_eval.py, which imports the UNCHANGED canonical
evaluator experiments/paper_expansion_20260919/evaluate.py and installs the T1o bindings (HERE, execution_guard,
source_hashes, resolve_case). The evaluator argv is produced by t1o_eval.translate() itself for timing pass 0 (so arm ->
pair / method / checkpoint path / cohort / optional flag are exactly what pass 0 ran), and only the --timing-pass value
is then set to the requested pass. (translate() refuses passes 1/2 for non-E6 mapped arms because the T1o plan only
pre-registered pass 0 for them; the extra passes are the user's 2026-11-09 decision, recorded here and in RESULTS.md.)
On top, this file rebinds ONLY:
  HERE             -> $T1OP_OUT (container-local output dir; evaluations/<key>/part0.json)
  execution_guard  -> t1op_gate.allocation_guard() (SLURM_JOB_ID == modal-<task id>), then T1o's own execution_guard
                      (execution_policy.json flags incl. the pass-0 optional flag of the arm + Slurm-id presence)
  require_release  -> t1op_gate.release_gate (contract diffed against the Turing pass-0 contract of the same arm/task)
  source_hashes    -> T1o's source_hashes plus this file's sha256 (key 'modal_setup/t1o_passes/t1op_eval.py')

  t1op_eval.py --arm <arm|native> --task {math,gsm,code,chat} --timing-pass {1,2}
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'rebuttal/runs/t1_objectives_20261107'))
import t1op_gate  # noqa: E402
import t1o_eval  # noqa: E402

canonical = t1o_eval.canonical
WRAPPER_KEY = 'modal_setup/t1o_passes/t1op_eval.py'


def execution_guard(preflight=False):
    t1op_gate.allocation_guard()
    if preflight:
        raise RuntimeError('Modal gate: full runs only')
    t1o_eval.execution_guard(preflight=False)


def require_release(path, key):
    contract = sys._getframe(1).f_locals['contract']  # canonical main()'s contract (read only)
    t1op_gate.release_gate(contract, key, extra_code_key=WRAPPER_KEY)


def source_hashes():
    return dict(t1o_eval.source_hashes(), **{WRAPPER_KEY: t1op_gate.sha(__file__)})


def main(argv):
    def value(flag):
        return argv[argv.index(flag) + 1]
    arm, task, timing_pass = value('--arm'), value('--task'), value('--timing-pass')
    if len(argv) != 6 or timing_pass not in ('1', '2'):
        raise SystemExit('usage: t1op_eval.py --arm A --task T --timing-pass {1,2}')
    t1o_eval.T.verify_pins('eval')
    out = t1o_eval.translate(['--arm', arm, '--task', task, '--timing-pass', '0'])
    i = out.index('--timing-pass')
    assert out[i + 1] == '0' and '--preflight' not in out and '--worker' not in out, out
    out[i + 1] = timing_pass
    print('t1op_eval: evaluator argv', out, 'cohort', t1o_eval.COHORT, flush=True)
    canonical.HERE = Path(os.environ['T1OP_OUT'])
    canonical.execution_guard = execution_guard
    canonical.require_release = require_release
    canonical.source_hashes = source_hashes
    sys.argv = out
    canonical.main()


if __name__ == '__main__':
    main(sys.argv[1:])
