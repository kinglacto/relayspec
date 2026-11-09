#!/usr/bin/env python3
"""X5 S1 binding (CPU): the paper's experiments/paper_expansion_20260919/bind_selected.py (SHA-256 pinned fa9cbbbc)
writes the subset-43 fit manifest consumed by fit_lora.py.

  python x5_bind.py --scope 8b_{math,codealpaca}

Executed from its original path with exactly ONE source-text substitution (must occur once): the manifest loop runs
over subset 43 only,  `for seed,s in selected.items():` -> `for seed,s in [(43,selected[43])]:`  (subset 44 is not
collected by X5). Both selection contracts are still read and asserted against the collection contract. Arguments:
  --collection <package>/s1/collection/8b_<d>/<released collection key>
  --reuse-audit <package>/data/s1/reuse/8b_<d>_empty_reuse.json   (no 8B cache survives: empty approval, as E9)
Rebound: HERE -> s1/bind_root (prompt_data, cache_inventory = symlinks to data/s1/; manifests/ output). Everything
else (record rule min(len(full), len(prompt)+4096), per-record checks incl. the 20,480-wide features, decontamination
against the 128 Table-2 prompts by ID and rendered tokens, manifest fields) is the paper's code."""
import sys, types
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x5_common as X  # noqa: E402

SOURCE = X.X / 'bind_selected.py'
BIND_ROOT = PKG / 's1/bind_root'
SUBSTITUTION = ('for seed,s in selected.items():', 'for seed,s in [(43,selected[43])]:')


def substituted_source(text=None):
    text = SOURCE.read_text() if text is None else text
    assert text.count(SUBSTITUTION[0]) == 1
    return text.replace(*SUBSTITUTION)


def bind_root():
    (BIND_ROOT / 'manifests').mkdir(parents=True, exist_ok=True)
    for name in ('prompt_data', 'cache_inventory'):
        link = BIND_ROOT / name
        if not link.is_symlink():
            link.symlink_to(X.S1_DATA / name)
        assert link.resolve() == (X.S1_DATA / name).resolve()
    return BIND_ROOT


def collection_folder(scope):
    rel = sorted((PKG / 'validation').glob(f'collection_{scope}_*_release.json'))
    assert len(rel) == 1, f'expected one released collection for {scope}, found {len(rel)}'
    key = X.read(rel[0])['contract']
    assert X.read(PKG / f's1/collection/{scope}/{key}/capture_summary.json')['complete']
    return f'{X.REL}/s1/collection/{scope}/{key}'


def main():
    scope = sys.argv[sys.argv.index('--scope') + 1]
    assert scope in X.SCOPES.values()
    X.guard('x5_s1_authorized')
    X.verify()
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(X.X))
    mod = types.ModuleType('bind_selected'); mod.__file__ = str(SOURCE)
    exec(compile(substituted_source(), str(SOURCE), 'exec'), mod.__dict__)
    mod.HERE = bind_root()
    out = BIND_ROOT / f'manifests/{scope}_subset{X.SUBSET}.json'
    if out.exists():
        raise SystemExit(f'{out} exists; manifests are never overwritten')
    sys.argv = [str(SOURCE), '--scope', scope, '--collection', collection_folder(scope),
                '--reuse-audit', f'{X.REL}/data/s1/reuse/{scope}_empty_reuse.json']
    mod.main()
    m = X.read(out)
    print('MANIFEST', scope, X.SUBSET, m['contract'], len(m['items']), flush=True)


if __name__ == '__main__':
    main()
