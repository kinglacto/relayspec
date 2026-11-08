#!/usr/bin/env python3
"""Local CPU preparation (already run; re-runnable, deterministic). Writes only inside this package.

  python3 -B stage_reference.py

1. Copies the paper serving inputs read by server.py/benchmark.py/report.py (request file, systems prompts, router
   arrays, results/workload.json, results/router.json) byte-identically into data/paper_setup and data/paper_results.
2. Recomputes the paper's Figure 4 client-sweep cells by executing the UNCHANGED paper report.py (paper_exec, R ->
   a temporary staging folder with links to the 15 preserved measurement files) and checks every value against
   paper/data/sweep/evidence.json (the source of ICLR_v2/figures/relayspec_serving.pdf). Writes
   data/reference/paper_serving_cells.json (metrics + memory + resolved engine configuration + job ids).
3. Records hashes of the reference-only derivation sources.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_l9 as C  # noqa: E402
import paper_exec  # noqa: E402

EVIDENCE = C.ROOT / 'paper/data/sweep/evidence.json'


def copy_inputs():
    for rel, want in C.SETUP_FILES.items():
        src, dst = C.PEAK / 'setup' / rel, HERE / 'data/paper_setup' / rel
        assert C.sha(src) == want, rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        assert C.sha(dst) == want
    out = {}
    for name in C.RESULT_FILES:
        src, dst = C.PEAK / 'results' / name, HERE / 'data/paper_results' / name
        shutil.copyfile(src, dst)
        out[name] = C.sha(dst)
    return out


def paper_cells():
    files = sorted(C.PEAK.glob('measurements/peak_clients_trial0_full_oracle_*_c*.json'))
    assert len(files) == 15, len(files)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp)
        (stage / 'measurements').mkdir()
        (stage / 'results').mkdir()
        for f in files:
            (stage / 'measurements' / f.name).symlink_to(f)
        for name in C.RESULT_FILES:
            shutil.copyfile(C.PEAK / 'results' / name, stage / 'results' / name)
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):   # report.py prints its table
            paper_exec.run_module(C.PEAK / 'report.py', {'R': stage}, after=('R',), name='__main__')
        table = json.loads((stage / 'results/table.json').read_text())
    evidence = {(z['method'], z['concurrency']): z for z in json.loads(EVIDENCE.read_text())['serving']
                if z['size'] == 'qwen4b' and z['policy'] == 'oracle' and z['concurrency'] in C.CLIENTS}
    cells, checks = [], []
    for row in table:
        f = C.PEAK / 'measurements' / f"peak_clients_trial0_full_oracle_{row['method']}_c{row['concurrency']}.json"
        raw = json.loads(f.read_text())
        ev = evidence[(row['method'], row['concurrency'])]
        for k_rep, k_ev in [('aggregate_serving_tps', 'aggregate_serving_tps'), ('mean_request_tps', 'mean_request_tps'),
                            ('mean_latency_seconds', 'mean_latency_seconds'), ('mean_ttft_seconds', 'mean_ttft_seconds'),
                            ('mean_tpot_seconds', 'mean_tpot_seconds'), ('wall_seconds', 'workload_seconds')]:
            assert abs(row[k_rep] - ev[k_ev]) <= 1e-9 * max(1, abs(ev[k_ev])), (row['method'], row['concurrency'], k_rep)
        if row['method'] != 'ar':
            assert abs(row['acceptance'] - ev['acceptance']) <= 1e-9, (row['method'], row['concurrency'])
        checks.append([row['method'], row['concurrency']])
        worker = raw['after']['worker'][0]
        cells.append(dict(method=row['method'], concurrency=row['concurrency'], source=str(f.relative_to(C.ROOT)),
                          source_sha256=C.sha(f), slurm_job_id=raw['slurm_job_id'], requests=row['requests'],
                          aggregate_serving_tps=row['aggregate_serving_tps'], mean_request_tps=row['mean_request_tps'],
                          wall_seconds=row['wall_seconds'], mean_latency_seconds=row['mean_latency_seconds'],
                          mean_ttft_seconds=row['mean_ttft_seconds'], mean_tpot_seconds=row['mean_tpot_seconds'],
                          acceptance=row['acceptance'], jit_events_during_measurement=raw['jit_events_during_measurement'],
                          allocated_bytes=worker['allocated_bytes'], reserved_bytes=worker['reserved_bytes'],
                          device=worker['device'], device_uuid=worker['device_uuid'],
                          resolved_configuration=raw['before'].get('resolved_configuration'),
                          request_file=raw['request_file'], trial=raw['trial'], warmup_seconds=raw['warmup_seconds']))
    return cells, checks


def node_pins():
    """Copies of the node-side pins node_check.py needs (so the L9 bundle does not depend on other packages' files)."""
    import ast
    exp_path = C.ROOT / 'rebuttal/runs/node_stage_20261106/expected_model_hashes.json'
    exp = json.loads(exp_path.read_text())
    C.write(HERE / 'data/reference/expected_4b_model_hashes.json', dict(
        source=str(exp_path.relative_to(C.ROOT)), source_sha256=C.sha(exp_path),
        hashes={k: v for k, v in exp.items() if k.startswith('dflash_qwen3_4b/')}))
    stage = C.L1 / 'stage_assets.py'
    tree = ast.parse(stage.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'ADAPTERS' for t in n.targets))
    adapters = eval(compile(ast.Expression(node.value), str(stage), 'eval'), {'__builtins__': {}}, {'dict': dict})
    C.write(HERE / 'data/reference/adapter_pins.json', dict(source=str(stage.relative_to(C.ROOT)), source_sha256=C.sha(stage),
                                                            adapters={k: {**v['hf'], **v['local']} for k, v in adapters.items()},
                                                            revisions={k: [v['repo'], v['revision']] for k, v in adapters.items()}))


def main():
    node_pins()
    results = copy_inputs()
    cells, checks = paper_cells()
    fivew_prepare = C.sha(C.FIVEW / 'prepare_banks.py')
    C.write(HERE / 'data/reference/paper_serving_cells.json', dict(
        note='Paper Figure 4 client sweep (peak_clients_trial0, explicit target IDs, server capacity 32), recomputed '
             'with the unchanged report.py and matched to paper/data/sweep/evidence.json for every cell.',
        evidence_sha256=C.sha(EVIDENCE), report_py_sha256=C.sha(C.PEAK / 'report.py'), cells=cells,
        evidence_cells_matched=checks, results_files=results,
        derivation_sources=dict(C.DERIVED_FROM, **{'experiments/dflash_fivew_deployment_20260912/prepare_banks.py': fivew_prepare})))
    print('REFERENCE_OK', len(cells), 'cells matched to evidence.json')


if __name__ == '__main__':
    main()
