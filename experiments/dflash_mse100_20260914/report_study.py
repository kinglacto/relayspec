"""Assemble the current T1 report from audited, completed-result tables."""
import hashlib
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]

def main():
    source = ROOT / 'results'
    names = ['controls.md', 'recipe_comparison.md', 'table.md', 'lora_coverage.md', 'architecture.md', 'geometry.md', 'probes.md', 'probes_code.md', 'serving.md', 'standalone_output_agreement.md']
    inputs = [ROOT / 'method.md'] + [source / name for name in names]
    assert all(p.exists() for p in inputs)
    report = ['# T1: reconstruction coverage, interface capacity and deployment', '',
              '**Status: stopped by user.** Training is complete; unfinished evaluation/serving cohorts were stopped. Missing measurements are not estimated or filled with diagnostic timings. T2/T3/T4 remain paused.', '',
              'Selected practical five-map recipe: **MSE50,8,192 examples,three epochs,LR1e-3**, final checkpoint. Selection compares the recorded recipes, including their different learning rates. It does not establish that MSE dominates token objectives under every optimizer or initialization.', '',
              'The16k MSE50 endpoint is reused from the completed matching fit; no new16k training is charged. The three LoRA coverage rows are companion experiments, not cross-size T1 variants.', '',
              '[Raw/current result files](../experiments/dflash_mse100_20260914/results/) · [Reproduction method](../experiments/dflash_mse100_20260914/method.md)', '']
    for p in inputs:
        text = p.read_text()
        # Shift headings into the consolidated document; do not alter numbers.
        text = '\n'.join('#' + line if line.startswith('#') else line for line in text.splitlines())
        report += [text, '']
    half_path = ROOT.parent / 'dflash_mse50_20260914/results/table.json'
    half = json.loads(half_path.read_text())
    rows = [r for r in half if r['fit'] == 'T1_mse50_n16384_e3_lr0.001']
    report += ['## Reused16k MSE50 endpoint', '', '| Task | TPS | × native | Observed AR TPS ratio | Acceptance | Fit min |', '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        report.append(f"| {r['task']} | {r['mean_tps']:.4f} | {r['mean_tps_speedup_vs_native']:.4f} | {r['mean_tps_speedup_vs_ar']:.4f} | {r['acceptance']:.4f} | {r['fit_seconds']/60:.2f} |")
    report += ['', 'Fit time is repeated for readability; all four tasks share one fitted checkpoint.', '',
               '## Mechanism plot', '', '![Measured Math intervention effects](../experiments/dflash_mse100_20260914/results/figures/math_interventions.svg)', '', '## Scaling plots', '',
               '![Recipe performance and acceptance across example counts](../experiments/dflash_mse100_20260914/results/figures/recipe_scaling.svg)', '',
               '![Recipe fitting cost](../experiments/dflash_mse100_20260914/results/figures/recipe_cost.svg)', '',
               'These plots compare measured4k/8k endpoints. Separate timing passes and different loss-specific learning rates preclude interpreting small TPS differences as isolated coverage effects. No confidence intervals or extrapolated scaling law are claimed.', '',
               '## Provenance and limitations', '',
               'Pinned model revisions, code hashes, export hashes and evaluation contracts are retained in the per-fit metadata and validation receipts. Dataset source-revision reconciliation noted in the method remains outstanding. Feature persistence, preprocessing, initializer and export costs must be added before quoting an end-to-end adaptation budget. The local report assembly manifest records every incorporated document hash.', '',
               'Full acceptance histograms and survival probabilities are available in [selected_acceptance_distribution.csv](../experiments/dflash_mse100_20260914/results/selected_acceptance_distribution.csv). These standalone counters are distinct from the serving scheduler counters. Both include their documented bonus/correction convention.', '']
    target = REPO / 'experiment_logs/2026-09-14_dflash_t1_pruned_sweep.md'
    target.write_text('\n'.join(report))
    assets = [half_path] + [source / 'figures' / name for name in (
        'math_interventions.svg', 'recipe_scaling.svg', 'recipe_cost.svg',
        'math_interventions_provenance.json', 'provenance.json')]
    assert all(p.exists() for p in assets)
    manifest = {'report': str(target.relative_to(REPO)), 'status': 'stopped by user',
                'report_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                'source_sha256': {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs + assets},
                'sixteen_k_cohorts': len(rows)}
    (source / 'study_report_sources.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(target, 'reused16k cohorts', len(rows))

if __name__ == '__main__':
    main()
