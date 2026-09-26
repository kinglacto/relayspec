#!/usr/bin/env python3
"""CPU check (no torch, no GPU): pinned historical sources are byte-identical, each wrapper's
substitutions apply exactly once and compile, and only locations change. Run locally and on nodes."""
import difflib, os, sys
import pinned

os.environ.setdefault('EAGLE_REPEAT_SEED', '43')
cases = {}
real_run = pinned.run
def capture_run(rel, repl, dry=False):
    cases[rel] = (repl, real_run(rel, repl, dry=True))
pinned.run = capture_run
for w in ('capture', 'train_fit'):
    sys.argv = [w]; __import__(w)
sys.argv = ['evaluate_pass', '--domain', 'math', '--kind', 'eagle', '--preflight']; __import__('evaluate_pass')
for rel, (repl, text) in cases.items():
    orig = (pinned.ROOT / rel).read_text().splitlines()
    diff = [l for l in difflib.unified_diff(orig, text.splitlines(), lineterm='', n=0) if l[:1] in '+-' and l[:3] not in ('+++', '---')]
    assert len(diff) == 2 * len(repl), (rel, diff)
    print('OK', rel); [print('   ', l[:200]) for l in diff]
print('pins verified; all substitutions exact and compiled')
