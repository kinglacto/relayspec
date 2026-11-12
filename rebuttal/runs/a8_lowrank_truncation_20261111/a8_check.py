#!/usr/bin/env python3
"""A8 required-files check: every line of required_files.sha256 is '<sha256>  <path>', path relative to the node root
(/tmp/yashas.kotre/spec_decode) or 'HOME/<name>' for the A8 scripts in ~/spec_decode/rebuttal/a8/. Exits non-zero on
any mismatch or missing file."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_a8 as C  # noqa: E402

bad = []
lines = [l.split(None, 1) for l in (C.HOME_PKG / 'required_files.sha256').read_text().splitlines() if l.strip()]
for want, rel in lines:
    rel = rel.strip()
    p = C.HOME_PKG / rel[5:] if rel.startswith('HOME/') else C.NODE_ROOT / rel
    got = C.sha(p) if p.is_file() else 'missing'
    if got != want:
        bad.append((rel, got))
print('A8_CHECK', f'{len(lines) - len(bad)}/{len(lines)} ok', bad, flush=True)
sys.exit(1 if bad else 0)
