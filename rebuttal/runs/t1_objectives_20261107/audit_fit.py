#!/usr/bin/env python3
"""Machine audit of fits (CPU, 2 cores, 15G). Gate G2 (preflight: all arms at once) and per-fit audits (full).

  audit_fit.py --stage preflight [--set core|mse32|t4]  # after the fit-preflight jobs (3 updates on 8 examples / 2 for T4)
  audit_fit.py --stage full --arm <arm>               # after each full fit

Checks (T1 phase2-loop arms): summary complete, preflight flag, examples, update count, 52,428,800 trainable parameters,
contract_sha256 == revision(T1.json) (the paper's d24623bd...), code_sha256 == the paper fits' code map except the two
later-added T2 files, the loop's cell == the expected cell (paper cells: identical to the paper's own fit summary where it
exists locally; new cells: the paper base cell/template with only id/lr (+ rebuttal block) changed), mse25
rerun_source_sha256 == 7947c7dc... (the canonical T1 fit's), finite losses; export = one BF16 fc.weight 2560x20480 +
export.json (source draft, source embedding/head model, layers [1,9,17,25,33], kind fivew, contract); interface.pt fusion
== the staged source draft fc.weight, maps 5x2560x4096, initial-map digest (must agree across arms), CPU re-fold of
[F_i W_i] vs the export; instrumentation present with the expected counts. Full stage adds DIAGNOSTICS: both Eq. 5 terms
of the final maps (example-weighted, as in the loss) on two fixed 64-example sets at the canonical 25% positions of the
S2 half cache: rows 0-63 (in every arm's training data) and rows 8192-8255 (held out for the 8,192-example arms).
Reproduction (informational, not a gate): first logged loss vs the paper fit's first loss for paper cells.
Writes <pkg>/audit/fit_<stage>_<arm|all>.json (+ log copy); prints FIT_AUDIT_PASSED or exits 1.
"""
import argparse
import copy
import importlib.util
import math
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402

LATER_ADDED = {'experiments/dflash_phase2_20260913/finalize_t2.py', 'experiments/dflash_phase2_20260913/generate_t2.py'}
MSE25_SOURCE_DIGEST = '7947c7dc6d1849b59b8a21190284e8b14c3272f6d6ff69f0ea73836c90a59102'
PARAMS = 5 * 2560 * 4096
DIAG_SETS = {'rows_0_63': range(0, 64), 'rows_8192_8255': range(8192, 8256)}
PREFLIGHT_SETS = {'core': [k for k, v in T.ARMS.items() if not v.get('optional')], 'mse32': ['e10_mse32_lr1e-4'],
                  't4': list(T.T4_ARMS)}


def expected_cell(arm, preflight):
    """The `cell` dict the unchanged loop writes into summary.json for this arm (built from the ORIGINAL manifests)."""
    a = T.ARMS[arm]
    if a['trainer'] == 'mse25':
        manifest = T.read(T.MSE25 / 'manifest.json')
        cells = {c['id']: c for c in manifest['fits']}
        if a.get('paper_cell'):
            f = dict(cells[a['cell']])
        else:
            f = copy.deepcopy(cells[a['base_cell']])
            f['id'], f['recipe']['lr'] = a['cell'], a['lr']
            f['rebuttal'] = dict(package=T.REL, arm=arm, eq5=a['eq5'], base_cell=a['base_cell'])
            f = dict(f)
        f['loss'] = 'mse'
        f['recipe'] = dict(f['recipe'])
        f['recipe'].update(anchors=None, sampling_fraction=.25, segment='prompt_response')
        return f
    template = next(x for x in T.read(T.OLD / 'setup/manifest.json')['fits'] if x['id'] == f"T1_fivew_{a['loss']}_n4096_a32")
    f = dict(copy.deepcopy(template))
    if a['trainer'] == 'hybrid':
        f['rebuttal'] = dict(package=T.REL, arm=arm, objective='reconstruction(Eq.5, 25% positions, fp32) + lambda * AUF(32 anchors)',
                             hybrid_lambda=a['lam'])
    f['recipe'] = dict(f['recipe'])
    f['id'] = a['cell']
    f['recipe'].update(epochs=a['epochs'], examples=a['examples'], lr=float(repr(float(a['lr']))), anchors=a['anchors'])
    return f


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_interface_tools():
    sys.path.insert(0, str(T.OLD))
    import interfaces  # noqa
    return interfaces


def source_fusion_and_norm():
    import torch
    from safetensors.torch import load_file
    cfg = T.read(T.CONFIG)
    draft = T.ROOT / cfg['source_draft']
    w = load_file(str(draft / 'model.safetensors'))
    eps = T.read(draft / 'config.json')['rms_norm_eps']
    return w['fc.weight'].float(), w['hidden_norm.weight'].float(), eps


def diagnostics(maps, fusion, gain, eps):
    """Example-weighted Eq. 5 terms of the final maps on the fixed sets (25% positions of the S2 half cache)."""
    import torch
    interfaces = load_interface_tools()
    quarter = module(T.MSE25 / 'sampling.py', 't1o_diag_mse25_sampling')
    torch.set_num_threads(2)
    interface = interfaces.Interface(fusion, 4096, 'fivew')
    with torch.no_grad():
        interface.W.copy_(maps)
    rec = interfaces.Reconstruction(interface, gain, eps)
    rows = T.read(T.COHORT)['rows']
    out = {}
    for name, idx in DIAG_SETS.items():
        layer_values, context_values = [], []
        for i in idx:
            r = torch.load(T.HALF / f"{T.p2digest(rows[i]['id'])}.pt", weights_only=True, mmap=True, map_location='cpu')
            pos = quarter.select_positions(r['token_hash'], r['prompt_length'], r['sequence_length'], 'prompt_response')
            lookup = {p: j for j, p in enumerate(r['positions'])}
            j = [lookup[p] for p in pos]
            x, y = r['paired_target'][j].float(), r['paired_source'][j].float()
            with torch.no_grad():
                z = interface.map_features(x)
                layer = interfaces.relative_mse(z.reshape(len(j), 5, 2560), y.reshape(len(j), 5, 2560)).mean(-1)
                context = interfaces.relative_mse(rec.norm(torch.nn.functional.linear(z, fusion)),
                                                  rec.norm(torch.nn.functional.linear(y, fusion)))
            layer_values.append(float(layer.mean()))
            context_values.append(float(context.mean()))
        out[name] = dict(examples=len(layer_values), per_stream=sum(layer_values) / len(layer_values),
                         fused_context=sum(context_values) / len(context_values),
                         eq5=sum(layer_values) / len(layer_values) + sum(context_values) / len(context_values))
    return out


def audit_arm(arm, preflight, with_diagnostics):
    import torch
    from safetensors.torch import load_file
    a = T.ARMS[arm]
    run = T.run_dir(arm, preflight)
    ref = T.read(PKG / 'reference/paper_reference.json')
    problems, report = [], dict(arm=arm, run=str(run), preflight=preflight)

    def need(cond, message):
        if not cond:
            problems.append(message)
        return bool(cond)

    s = T.read(run / 'summary.json')
    hist = s.get('history', [])
    losses = [h['loss'] for h in hist]
    report['history'] = dict(first=hist[0] if hist else None, last=hist[-1] if hist else None, logged=len(hist))
    need(s.get('complete') and losses and all(math.isfinite(v) for v in losses), 'incomplete or non-finite loss history')
    if a['trainer'] == 'fit_cross':
        need(s.get('preflight') == preflight and s.get('updates') == (2 if preflight else 6144), 'fit_cross update count')
        report['contract'] = s.get('contract')
    else:
        n = 8 if preflight else a['examples']
        need(s.get('preflight_only') == preflight and s.get('examples') == n and s.get('updates') == n * a['epochs'] // 8,
             f"examples/updates {s.get('examples')}/{s.get('updates')}")
        need(s.get('trainable_parameters') == PARAMS, 'trainable parameter count')
        need(s.get('contract_sha256') == T.CONFIG_REVISION, 'phase2 contract differs from the paper T1 contract')
        diff = sorted(k for k in set(s['code_sha256']) | set(ref['fits']['T1_mse25_n16384_e3_lr0.001']['code_sha256'])
                      if s['code_sha256'].get(k) != ref['fits']['T1_mse25_n16384_e3_lr0.001']['code_sha256'].get(k))
        report['code_diff_vs_paper'] = diff
        need(set(diff) <= LATER_ADDED, f'code map differs from the paper fits: {diff}')
        expect = expected_cell(arm, preflight)
        need(s['cell'] == expect, f"cell differs from the expected cell: {T.field_diff(s['cell'], expect)}")
        paper = ref['fits'].get(a['cell']) if a.get('paper_cell') else None
        if paper:
            need(s['cell'] == paper['cell'], f"paper cell differs: {T.field_diff(s['cell'], paper['cell'])}")
            if not preflight:
                report['reproduction'] = dict(first_loss=losses[0], paper_first_loss=paper['first_loss'],
                                              first_loss_rel_diff=abs(losses[0] - paper['first_loss']) / paper['first_loss'],
                                              last_loss=losses[-1], paper_last_loss=paper['last_loss'],
                                              training_seconds=s['training_seconds'], paper_training_seconds=paper['training_seconds'])
        if a['trainer'] == 'mse25':
            need(s.get('rerun_source_sha256') == MSE25_SOURCE_DIGEST, 'mse25 loop source digest differs from the canonical fit')
            if a.get('paper_cell'):
                need(s.get('sampling_manifest') == T.read(T.MSE25 / 'manifest.json'), 'sampling manifest differs from the original')
    export = load_file(str(run / 'export/overrides.safetensors'))
    w = export.get('fc.weight')
    need(set(export) == {'fc.weight'} and w is not None and w.dtype == torch.bfloat16 and tuple(w.shape) == (2560, 20480),
         'export is not one BF16 fc.weight 2560x20480')
    ej = T.read(run / 'export/export.json')
    cfg = T.read(T.OLD / f"configs/{a['pair']}.json")
    need(ej.get('base_draft') == cfg['source_draft'] and ej.get('embedding_head_model') == cfg['source_model']
         and ej.get('layers') == cfg['target_layers'] and ej.get('kind') == 'fivew', 'export.json fields')
    report['export_sha256'] = T.sha(run / 'export/overrides.safetensors')
    iface = torch.load(run / 'interface.pt', weights_only=True, map_location='cpu')
    maps, fusion = iface['maps'].float(), iface['fusion'].float()
    need(tuple(maps.shape) == (5, 2560, 4096) and torch.isfinite(maps).all(), 'maps shape/finite')
    if a['pair'] == 'T1':
        src_fusion, gain, eps = source_fusion_and_norm()
        need(torch.equal(fusion, src_fusion), 'frozen fusion differs from the staged source draft fc.weight')
        report['initial_sha'] = T.digest(iface['initial'].float().flatten()[:: 9973].tolist()) if 'initial' in iface else None
    folded = torch.cat([f @ m for f, m in zip(fusion.chunk(5, 1), maps)], 1).bfloat16()
    exact = float((folded == w).float().mean())
    report['refold'] = dict(exact_fraction=exact, max_abs_diff=float((folded.float() - w.float()).abs().max()),
                            export_absmax=float(w.float().abs().max()))
    need(exact >= 0.99, f'CPU re-fold agrees on only {exact:.4f} of entries')
    inst = sorted(run.glob('instrumentation_*.json'))
    if not inst:
        need(False, 'instrumentation missing')
    else:
        values = [T.read(p) for p in inst]
        steps = sum(v['grad_norm']['count'] for v in values)
        upd = s.get('updates') or s.get('total_steps')
        norms = [x[0] for v in values for x in v['grad_norm']['values']]
        report['instrumentation'] = dict(files=[p.name for p in inst], grad_norm_records=steps,
                                         clipped_fraction=sum(x > 1 for x in norms) / max(1, len(norms)),
                                         grad_norm_last_100_mean=sum(norms[-100:]) / max(1, len(norms[-100:])),
                                         eq5_records=sum(v['eq5_terms']['count'] for v in values),
                                         hybrid_records=sum(v['hybrid_terms']['count'] for v in values))
        if len(inst) == 1:   # resumed runs log per job; counts then add up only across files
            need(steps == upd, f'grad-norm records {steps} != updates {upd}')
            if a.get('eq5'):
                need(report['instrumentation']['eq5_records'] == 2 * upd, 'Eq. 5 term records != 2 x updates')
            if a['trainer'] == 'hybrid':
                need(report['instrumentation']['hybrid_records'] == 2 * upd, 'hybrid term records != 2 x updates')
    if with_diagnostics and a['pair'] == 'T1':
        report['diagnostics'] = diagnostics(maps, fusion, gain, eps)
    report['problems'] = problems
    report['passed'] = not problems
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['preflight', 'full'], required=True)
    ap.add_argument('--arm')
    ap.add_argument('--set', choices=sorted(PREFLIGHT_SETS), default='core')
    ap.add_argument('--no-diagnostics', action='store_true')
    a = ap.parse_args()
    T.guard('fit_preflight_authorized' if a.stage == 'preflight' else 'fit_authorized')
    if a.stage == 'preflight':
        arms = PREFLIGHT_SETS[a.set]
        reports = {arm: audit_arm(arm, True, False) for arm in arms}
        initial = {r.get('initial_sha') for r in reports.values() if r.get('initial_sha')}
        result = dict(stage='preflight', set=a.set, arms=reports, initial_map_digests=sorted(initial),
                      passed=all(r['passed'] for r in reports.values()) and len(initial) <= 1)
        name = f'fit_preflight_{a.set}.json'
    else:
        result = audit_arm(a.arm, False, not a.no_diagnostics)
        result['stage'] = 'full'
        name = f'fit_full_{a.arm}.json'
    result['job'] = os.environ.get('SLURM_JOB_ID')
    T.write(PKG / 'audit' / name, result)
    T.write(Path(T.LOGS) / name, result)
    print('FIT_AUDIT_PASSED' if result['passed'] else 'FIT_AUDIT_FAILED', name, flush=True)
    sys.exit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
