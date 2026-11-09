#!/usr/bin/env python3
"""node09 (EAGLE venv, before x3_eval.py): recreate an X3 export from the released EAGLE-3 file and the relayed fc.weight,
with the paper trainer's own steps (load_file(released); state['fc.weight'] = W; save_file; copy config.json). The result
must have the eval release's sha256 (checked here and again by x3_eval.py).
  x3_rebuild.py --arm <aid> --domain d"""
import sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import x3_common as X  # noqa: E402
RELAY = Path('/home/yashas.kotre/spec_decode/rebuttal/x3/relay')


def main():
    from safetensors.torch import load_file, save_file
    argv = sys.argv[1:]
    aid, d = argv[argv.index('--arm') + 1], argv[argv.index('--domain') + 1]
    want = X.read(PKG / 'validation' / f'eval_{aid}_{d}_release.json')['export_sha256']
    eagle = X.ROOT / X.read(X.C7.READY / 'setup/qwen4b.json')['eagle']
    exp = X.fit_dir(aid) / 'runs' / d / 'export'
    if (exp / 'model.safetensors').is_file() and X.sha(exp / 'model.safetensors') == want:
        print('REBUILD_OK (exists)'); return
    exp.mkdir(parents=True, exist_ok=True)
    state = load_file(str(eagle / 'model.safetensors'))
    state['fc.weight'] = load_file(str(RELAY / f'{aid}__{d}.safetensors'))['fc.weight'].contiguous()
    save_file(state, str(exp / 'model.safetensors'))
    (exp / 'config.json').write_bytes((eagle / 'config.json').read_bytes())
    got = X.sha(exp / 'model.safetensors')
    assert got == want, f'rebuilt export sha {got} != released {want}'
    print('REBUILD_OK', aid, d, got)


if __name__ == '__main__':
    main()
