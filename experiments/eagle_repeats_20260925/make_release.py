#!/usr/bin/env python3
"""Write the manual-release receipts the unchanged historical code requires, only for subsets
whose automatic gate review passed, and only with an explicit reviewer statement.

  capture -> capture/subset<s>/validation/<d>_approved.json   (checked by capture_eagle.py)
  fit     -> fit/subset<s>/validation/<d>.json                 (checked by train.py and evaluate.py)
Then pack them into eagle_repeats_20260925_releases.tar (extracted by full jobs).
Usage: python make_release.py --stage capture --evidence "reviewed ... by <name>" [--only math_subset43 ...]
"""
import argparse, json, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['capture', 'fit'], required=True)
    ap.add_argument('--evidence', required=True); ap.add_argument('--only', nargs='*'); a = ap.parse_args()
    review = json.loads((HERE / 'audit' / f'{a.stage}_gate_review.json').read_text())
    for key, v in review.items():
        if a.only and key not in a.only:
            continue
        if not v['passed_automatic']:
            print('SKIP (automatic checks failed)', key); continue
        d, s = key.split('_subset'); s = int(s)
        dest = HERE / ('capture' if a.stage == 'capture' else 'fit') / f'subset{s}' / 'validation' / (f'{d}_approved.json' if a.stage == 'capture' else f'{d}.json')
        dest.parent.mkdir(parents=True, exist_ok=True)
        assert not dest.exists(), f'{dest} exists; never overwritten'
        dest.write_text(json.dumps(dict(passed=True, manual_audit=True, domain=d, subset_seed=s, stage=a.stage,
                                        evidence=a.evidence, automatic_checks=v['checks']), indent=2) + '\n')
        print('released', dest.relative_to(ROOT))
    files = sorted(str(p.relative_to(ROOT)) for p in HERE.glob('*/subset*/validation/*.json'))
    subprocess.run(['tar', '-cf', str(HERE / 'release' / 'eagle_repeats_20260925_releases.tar'), '-C', str(ROOT), *files], check=True)
    print('packed', len(files), 'receipts -> release/eagle_repeats_20260925_releases.tar (copy to /home/yashas.kotre/spec_decode/)')


if __name__ == '__main__':
    (HERE / 'release').mkdir(exist_ok=True); main()
