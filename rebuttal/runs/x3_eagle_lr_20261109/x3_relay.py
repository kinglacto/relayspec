#!/usr/bin/env python3
"""node08 (CPU, main venv): copy ONLY fc.weight of released X3 exports to home, for evaluation on node09 (node09 cannot read
node08 scratch; a full EAGLE-3 export is 437 MB, fc.weight 39 MB). Every other tensor of an X3 export equals the released
EAGLE-3 file (the paper trainer: state = load_file(released); state['fc.weight'] = folded; save_file), so x3_rebuild.py
recreates the export on node09 and x3_eval.py checks its sha256 against the eval release.
  x3_relay.py --domains d1,d2"""
import sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import x3_common as X  # noqa: E402
RELAY = Path('/home/yashas.kotre/spec_decode/rebuttal/x3/relay')


def main():
    from safetensors.torch import load_file, save_file
    doms = sys.argv[sys.argv.index('--domains') + 1].split(',')
    RELAY.mkdir(parents=True, exist_ok=True)
    n = 0
    for aid in X.ARMS:
        for d in doms:
            rel = PKG / 'validation' / f'eval_{aid}_{d}_release.json'
            if not rel.is_file():
                continue
            exp = X.fit_dir(aid) / 'runs' / d / 'export/model.safetensors'
            assert X.sha(exp) == X.read(rel)['export_sha256'], (aid, d)
            dst = RELAY / f'{aid}__{d}.safetensors'
            if not dst.exists():
                save_file({'fc.weight': load_file(str(exp))['fc.weight']}, str(dst)); n += 1
    print('RELAY_OK', n, 'new files in', RELAY)


if __name__ == '__main__':
    main()
