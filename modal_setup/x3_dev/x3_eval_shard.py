#!/usr/bin/env python3
"""Sharded X3 dev evaluation (user-approved 2026-11-09, coordinator message): runs the UNCHANGED
rebuttal/runs/x3_eagle_lr_20261109/x3_eval.py main() (guard, pins, release + export sha check, L7 chain, dev substitution)
and changes ONLY the evaluator worker arguments it passes, '--worker 0 --workers 2' -> '--worker k --workers 16' with k even.
rows[k::16] over k in {0,2,...,14} is exactly rows[0::2] (the 64-prompt dev split); greedy batch-1 generation is
per-prompt, so pooled tau over the union equals the unsharded tau. Output: <E>/measurements/<d>_eagle_part<k>.json.
  python modal_setup/x3_dev/x3_eval_shard.py --shard k --shards 16 --arm <aid> --domain d [--gatecheck]"""
import builtins
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[2] / 'rebuttal/runs/x3_eagle_lr_20261109'
argv = sys.argv[1:]
k = int(argv[argv.index('--shard') + 1]); n = int(argv[argv.index('--shards') + 1])
assert n == 16 and k % 2 == 0 and 0 <= k < n, (k, n)
for flag in ('--shard', '--shards'):
    i = argv.index(flag); del argv[i:i + 2]
sys.path.insert(0, str(PKG))
import x3_eval  # noqa: E402


def _exec(code, g):
    a = sys.argv
    i, j = a.index('--worker'), a.index('--workers')
    assert a[i + 1] == '0' and a[j + 1] == '2', a
    a[i + 1], a[j + 1] = str(k), str(n)
    print('x3_eval_shard: evaluator argv', a, flush=True)
    return builtins.exec(code, g)


x3_eval.exec = _exec          # module-global lookup precedes builtins: only x3_eval.main's exec call is affected
sys.argv = [str(PKG / 'x3_eval.py')] + argv
x3_eval.main()
