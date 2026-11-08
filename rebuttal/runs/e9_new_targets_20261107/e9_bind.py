#!/usr/bin/env python3
"""S1 binding for the new targets (CPU, 2 threads): the paper's UNCHANGED experiments/paper_expansion_20260919/
bind_selected.py writes the two fit manifests consumed by fit_lora.py.

  python e9_bind.py --scope 4b_{nacha,medical}

bind_selected.py is loaded from its original path (SHA-256 pinned fa9cbbbc) and its main() is run with
  --scope 4b_<d> --collection <package>/s1/collection/4b_<d>/<released collection key>
  --reuse-audit <package>/data/reuse/4b_<d>_empty_reuse.json   (a new domain has no cached record: empty approval)
Rebound names only: HERE (bind_selected's prompt_data/cache_inventory inputs and manifests/ output) -> s1/bind_root,
whose prompt_data and cache_inventory are symlinks to this package's data/ folders; evaluate.resolve_case (imported
inside bind_selected.main) -> common_e9.e9_case for the new scopes. Everything else - the record rule
min(len(full), len(prompt)+4096), the per-record checks (group ID, prompt token IDs, prefix, 12,800-wide features),
the decontamination against the evaluation file (IDs and rendered token sequences) and the manifest fields - is the
paper's code.
"""
import importlib.util
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_e9 import X, DOMAINS, SCOPE, PKG_REL, read  # noqa: E402
import common_e9  # noqa: E402
import pinned  # noqa: E402

BIND_ROOT = PKG / 's1/bind_root'


def bind_root():
    BIND_ROOT.mkdir(parents=True, exist_ok=True)
    (BIND_ROOT / 'manifests').mkdir(exist_ok=True)
    for name in ('prompt_data', 'cache_inventory'):
        link = BIND_ROOT / name
        if not link.is_symlink():
            link.symlink_to(PKG / 'data' / name)
        assert link.resolve() == (PKG / 'data' / name).resolve()
    return BIND_ROOT


def collection_folder(scope):
    rel = sorted((PKG / 'validation').glob(f'collection_{scope}_*_release.json'))
    assert len(rel) == 1, f'expected one released collection for {scope}, found {len(rel)}'
    key = read(rel[0])['contract']
    folder = PKG / f's1/collection/{scope}/{key}'
    assert read(folder / 'capture_summary.json')['complete']
    return f'{PKG_REL}/s1/collection/{scope}/{key}'


def main():
    scope = sys.argv[sys.argv.index('--scope') + 1]
    d = scope[3:]
    assert d in DOMAINS and scope == SCOPE[d]
    common_e9.guard('s1_authorized')
    pinned.verify('bind')
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(X))
    import evaluate
    canonical_case = evaluate.resolve_case

    def resolve_case(a):
        if a.pair is None and a.size == '4b' and a.domain in DOMAINS:
            return common_e9.e9_case(a.domain)
        return canonical_case(a)
    evaluate.resolve_case = resolve_case          # bind_selected.main does `from evaluate import resolve_case`
    spec = importlib.util.spec_from_file_location('bind_selected', X / 'bind_selected.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.HERE = bind_root()
    sys.argv = [str(X / 'bind_selected.py'), '--scope', scope, '--collection', collection_folder(scope),
                '--reuse-audit', f'{PKG_REL}/data/reuse/{scope}_empty_reuse.json']
    mod.main()
    for s in (43, 44):
        m = read(BIND_ROOT / f'manifests/{scope}_subset{s}.json')
        print('MANIFEST', scope, s, m['contract'], len(m['items']), flush=True)


if __name__ == '__main__':
    main()
