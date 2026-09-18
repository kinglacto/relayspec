"""Build a read-only filesystem catalogue; writes only directory_structure.md.

Does not load tensor/checkpoint contents, follow symlinks, or inspect credentials.
"""
from pathlib import Path
from collections import defaultdict
import os
import re

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'__pycache__', '.git', '.pytest_cache', 'site-packages', 'node_modules',
        'upstream', 'runtime_515', 'cache', '.cache', 'hf_cache', 'sources'}
CODE = {'.py', '.sh', '.sbatch', '.slurm'}


def walk(base):
    for folder, dirs, files in os.walk(base, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith('.venv')
                         and not (Path(folder)/d).is_symlink())
        for name in sorted(files):
            p = Path(folder)/name
            if not p.is_symlink():
                yield p


def link(p):
    r = p.relative_to(ROOT).as_posix()
    return f'[{r}](<{r}>)'


def title(p):
    for line in p.read_text(errors='replace').splitlines():
        if line.startswith('# '):
            return line[2:].replace('|', '\\|')
    return 'Supporting document; inspect its scope and provenance before use.'


def main():
    dest = ROOT/'directory_structure.md'
    old = dest.read_text()
    marker = '## Historical node06/node12 inventory (September 11 snapshot)'
    if marker in old:
        historical = old.split(marker, 1)[1]
    elif '## Node source snapshots' in old:
        historical = '\n\n## Node source snapshots'+old.split('## Node source snapshots', 1)[1]
        historical = historical.split('## Current AUF live-probe placement')[0]
    else:
        historical = ''
    lines = [INTRO.strip(), '', '## Root documents: plans, results, interpretation and provenance', '',
             '| Document | Contents / reading purpose |', '|---|---|']
    for p in sorted(ROOT.glob('*.md')):
        if p != dest:
            lines.append(f'| {link(p)} | {title(p)} |')
    lines += ['', '## Scientific experiment reports', '',
              'Each report below is a distinct source narrative. Consolidated Phase 1/2 reports are the primary navigation points; historical settings and results must not be pooled merely because filenames resemble one another.', '',
              '| Report | Study |', '|---|---|']
    for p in sorted((ROOT/'experiment_logs').glob('*.md')):
        lines.append(f'| {link(p)} | {title(p)} |')
    lines += ['', '## Experiment implementation and artifact catalogue', '',
              'Every local experiment directory is listed below. Code is indexed recursively by its real relative directory, including launch/setup scripts and nested transfer implementations. Artifact collections list actual file counts and examples; directory links expose the complete collection. These counts describe local regular files, not remote storage usage or completed-run counts. Check `complete` fields and cohort IDs in measurements before using a result.', '',
              'Common layout: `setup/` contains prompts, splits, configurations and launch receipts; `upstream/` contains vendored reference implementations; `modules/`, `checkpoints/`, and `exports/` contain fitted state and deployable weights; `features/`, `capture/`, `rollouts/`, and `data/` contain cached supervision; `measurements/` contains per-request records; `results/` contains derived tables; `validation/` contains technical checks, not scientific benchmark cohorts. Names vary by study; only paths actually present are listed.', '']
    for study in sorted((ROOT/'experiments').iterdir()):
        if not study.is_dir() or study.is_symlink() or study.name.startswith('_'):
            continue
        files = list(walk(study))
        code = defaultdict(list)
        artifacts = defaultdict(list)
        for p in files:
            if p.suffix in CODE:
                code[p.parent.relative_to(study).as_posix()].append(p.name)
            else:
                rel = p.relative_to(study)
                key = rel.parts[0] if len(rel.parts)>1 else '.'
                artifacts[key].append(p)
        lines += [f'### {study.name}', '', f'Location: {link(study)}.', '']
        readme = study/'README.md'
        if readme.exists():
            lines += [f'Study guide: {link(readme)} — {title(readme)}.', '']
        lines += ['**Code and scripts**', '']
        if not code:
            lines += ['No local first-party Python/shell entry point in this directory; use the linked artifacts or parent study.', '']
        for parent,names in sorted(code.items()):
            label = study if parent=='.' else study/parent
            lines += [f'- {link(label)}: '+', '.join(f'`{n}`' for n in names)+'.']
        lines += ['', '**Artifacts and supporting files**', '']
        for key,ps in sorted(artifacts.items()):
            folder = study if key=='.' else study/key
            # Root provenance/config files are all named; larger collections are indexed by actual subtree.
            examples = ps if key=='.' else ps[:8]
            names = ', '.join(f'`{p.relative_to(folder)}`' for p in examples)
            more = f'; {len(ps)-len(examples)} additional files in this collection' if len(ps)>len(examples) else ''
            lines.append(f'- {link(folder)} — {len(ps)} local files: {names}{more}.')
        opaque = [p for p in sorted(study.iterdir()) if p.is_dir() and (p.name in SKIP or p.name.startswith('.venv'))]
        for p in opaque:
            lines.append(f'- {link(p)} — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.')
        for p in sorted(study.iterdir()):
            if p.is_symlink():
                lines.append(f'- `{p.relative_to(ROOT)}` → `{os.readlink(p)}` (symlink; target availability is separate).')
        lines.append('')
    lines += ['', '## Shared code, paper builds, model staging and operational support', '']
    for name in ['scripts','tools','paper','papers','diagnostics','model_staging','research','sources','maintenance']:
        base=ROOT/name
        lines += [f'### {name}/', '']
        # Paper inventories include all TeX/bibliography/build entry points and grouped data/figures.
        for p in sorted(base.iterdir()):
            if p.name=='__pycache__': continue
            if p.is_file():
                lines.append(f'- {link(p)}')
            else:
                lines.append(f'- {link(p)} — '+('symlink; contents not traversed.' if p.is_symlink() else 'collection.'))
        if name in {'paper','diagnostics'}:
            groups=defaultdict(list)
            for p in walk(base):
                if p.parent==base: continue
                if p.suffix in CODE|{'.tex','.bib'}:
                    groups[p.parent.relative_to(base).as_posix()].append(p.name)
            for parent,names in sorted(groups.items()):
                lines.append(f'- {link(base/parent)}: '+', '.join(f'`{n}`' for n in names)+'.')
        lines.append('')
    lines += [FOOT.strip(), '', marker, '',
              'The following retained inventories are historical evidence only. Their paths, byte counts and synchronization decisions were not revalidated on node06/node12 during this update. They do not describe current job status or current node free space.', historical.rstrip(), '']
    dest.write_text('\n'.join(lines))
    print(f'Wrote {dest}: {len(lines)} catalogue entries/lines')


INTRO = r'''
# spec_decode — end-to-end research directory and artifact map

Audited 18 September 2026. This document maps the local workspace and distinguishes local evidence from remote tensor storage. It is a navigation catalogue, not a replacement for training recipes, scientific reports or live Slurm queries. No experiment was launched or modified by this inventory update.

Repository cleanup and preservation: [audit summary](maintenance/repository_cleanup_20260918/README.md), [experiment coverage](maintenance/repository_cleanup_20260918/coverage.md). That audit records exact removals, source recovery and remote storage checks; it does not infer scientific completeness from filenames.

## Start here

| Research area | Results / interpretation | Code and raw evidence | Paper |
|---|---|---|---|
| Phase 1: target-LoRA adaptation | [phase1_results.md](phase1_results.md), [phase1_probe.md](phase1_probe.md), [wmech.md](wmech.md), [interp.md](interp.md) | `experiments/dflash_auf32_20260912/`, `dflash_transformers_20260912/`, `dflash_fivew_probes_20260912/`; historical per-study directories below | [papers/phase1.pdf](papers/phase1.pdf), source `paper/main.tex` |
| Phase 2: cross-size/family transfer | [phase2.md](phase2.md) plan, [phase2_results.md](phase2_results.md), [phase2_probe.md](phase2_probe.md) | `experiments/dflash_phase2_20260913/`, `dflash_mse25_20260914/`, `dflash_phase2_final_20260915/`, `dflash_phase2_optimized_20260915/` | [papers/phase2.pdf](papers/phase2.pdf), source `paper/phase2/main.tex` |
| Original 8B → 4B-drafter study | [experiment_logs/dflash_cross_size.md](experiment_logs/dflash_cross_size.md) | `experiments/dflash_cross_size/` consolidated entry points and results; dated baseline, rollout and ablation directories retain backing assets | Historical cross-size evidence; distinguish from later Phase 2 recipes |
| MLP and EAGLE extensions | [new_phase1.md](new_phase1.md), [new_phase2.md](new_phase2.md) | `experiments/phase1_extensions_20260916/`, `experiments/dflash_extensions_20260916/` | `paper/extensions_new.tex`, `paper/phase2/extensions_new.tex` |
| Later EAGLE AUF rerun | [eagle_auf_results.md](eagle_auf_results.md) | `experiments/phase1_eagle_auf_20260916/` | Use this separate AUF evidence; earlier EAGLE MSE rows are a different recipe |
| Small-data scaling | [small_scaling.md](small_scaling.md) | `experiments/dflash_small_scaling_20260916/` — 20 fits, 35 completed cohorts, sizes 16/128/512/1024/2048; older larger-size studies remain separate | Do not assume later tables automatically entered an already-built PDF |
| KiCad task-quality and precision checks | `experiments/kicad_erc_accuracy_20260918/`; recent precision artifacts detailed below | Existing BF16 128-prompt outputs; fresh FP32 full128 outputs on node08/node09 | Recent diagnostics are not automatically incorporated into the papers |
| Stopped/partial probes | [incomplete.md](incomplete.md) | `experiments/dflash_fivew_probes_20260912/`, `paper/data/stopped/` | Deliberately separate from complete benchmark evidence; no permission to resume |

## Evidence flow and measurement conventions

1. Model/adapter selection and download provenance live in `model_staging/`, study `setup/`, manifests and pinned upstream directories.
2. Study setup defines the exact dataset, prompt IDs, train/eval split and chat template. Saved rollouts and paired features are reused by later studies; their presence does not imply a new generation run.
3. Training entry points consume those caches and write factors/maps, summaries and exports. Exported folded fusion weights are distinct from optimizer-state checkpoints.
4. Standalone Transformer evaluations write per-request token IDs, finish reasons, elapsed seconds and acceptance lengths. Concurrent vLLM measurements use separate serving code/configurations and must not be pooled with standalone timing.
5. Collectors/report scripts aggregate raw measurements into JSON/CSV/Markdown; paper builders consume those exports and generate TeX/figures/PDFs. File existence alone is not proof of a completed cohort or current PDF coverage.

TPS has two conventions in this repository: mean of per-request token/s and pooled `sum(output tokens)/sum(request seconds)`. Speedup must use the same convention and matched cohort for numerator/denominator. Acceptance lengths pool verifier-step emissions including the bonus token where recorded by the upstream generator. Exact trajectory agreement means the complete token-ID lists match, including their lengths; positional agreement percentages are a different statistic.

## Recent KiCad FP32/BF16 and ERC artifacts

All precision comparisons use the canonical 128 KiCad prompts, 8,192 maximum output tokens, greedy/nonthinking Transformers+SDPA and the active KiCad LoRA target. The same trained AUF export is loaded in either dtype; FP32 is an inference diagnostic, not new FP32 training. Target LoRA merging also occurs in the selected dtype.

- Target: Qwen3-4B plus `AbijahKaj/qwen3-4b-kicad-netlist`; target adapter directory `experiments/dflash_kicad_mechanism_20260908/adapter/`.
- Trained mapper: `experiments/dflash_auf32_20260912/modules/kicad_maps_full/maps_full/final.pt`; provenance in its `summary.json` and `experiments/dflash_transformers_20260912/assets/manifest.json`.
- Inference asset: `experiments/dflash_transformers_20260912/assets/kicad_maps_full.safetensors` (remote node08/node09 copies rehashed during this audit), SHA-256 `34c59fe19da4385b365e6e6b66466c3328b7eccda27cff0fb392b5681dd372a4`.
- Recipe: five independent full maps, 32,768,000 trainable parameters; AUF, 4,096 examples, 32 anchors/example, one epoch / 512 updates, LR 1e-4, seed 42, final checkpoint. This is distinct from fusion-r56.

| Evidence | Exact project-relative location | Availability / meaning |
|---|---|---|
| BF16 AR/native raw outputs | `experiments/dflash_transformers_20260912/measurements/kicad_bfloat16_full_rerun_baselines_part0.json` through `part7.json` | Local complete 128-prompt cohort |
| BF16 AUF raw outputs | `experiments/dflash_transformers_20260912/measurements/kicad_bfloat16_full_rerun_architectures_part0.json` through `part7.json`, method `maps_full` | Local complete cohort; other methods in these files are separate ablations |
| FP32 full cohort | `experiments/dflash_transformers_20260912/measurements/kicad_float32_full_fp32_full128_8k_part0.json` through `part7.json` | Local copies hash-verified against remote parts 0–3 on node08, 4–7 on node09. Each has 16 AR, native and maps_full records with `complete=true`; jobs 35168–35175 |
| Full FP32 launch | `experiments/dflash_transformers_20260912/setup/run_fp32_full128_8k.sh` | Local and staged script; `benchmark.py` and `run.sh` implement the actual evaluation |
| One-prompt FP32 checks | `measurements/kicad_float32_full_fp32_agreement8k_part0.json`, `kicad_float32_full_fp32_auf_agreement8k_part0.json` under the same study | Local copies verified against node09; jobs 35156 and 35165. Not the full128 cohort |
| Stopping-output check | `measurements/kicad_float32_full_fp32_stop_preflight8k_part0.json` | Local copy verified against node08; job 35166. Technical validation, not an additional benchmark cohort |
| BF16 cap2048 comparison | `measurements/kicad_bfloat16_full_auf_cap2048_part0.json` through `part3.json`; corresponding `native_cap2048` files | Local complete 128-prompt results; do not combine with 8192-cap timings |
| Cancelled long-cap work | `setup/kicad_longcontext32*.json`, `setup/kicad_longcontext32.md`, remote `measurements/kicad_bfloat16_full_longcontext32_preflight_part0.json` | Historical 32K attempt; job 35149 cancelled, full follow-on never launched. Filename “32” does not imply 32 evaluated prompts. Latest cap is 8192 |
| ERC scorer | `experiments/kicad_erc_accuracy_20260918/score.py` | Uses publisher validator on saved outputs; inspect CLI cohort/cap assumptions before reuse |
| Publisher ERC implementation | `experiments/kicad_erc_accuracy_20260918/upstream/erc_validator.py` | Pinned publisher validator; our 128-prompt greedy generation protocol is not the publisher's sampled 10-prompt evaluation protocol |
| ERC result | `experiments/kicad_erc_accuracy_20260918/results/erc8192.json` | Existing BF16 answers scored for AR/native/AUF; ERC validity is not exact token agreement or a full circuit-function proof |

Latest verified full-cohort comparison, using pooled TPS and its ratios (BF16 is not FP16):

| Precision | Method | Pooled TPS | Mean acceptance | TPS / AR TPS | TPS / native TPS | Full token agreement with same-precision AR |
|---|---|---:|---:|---:|---:|---:|
| BF16 | AR | 38.3184 | 1.0000 | 1.0000 | 0.2331 | 128/128, reference |
| BF16 | Native DFlash | 164.3630 | 5.9912 | 4.2894 | 1.0000 | 10/128 |
| BF16 | Five-map AUF | 308.1137 | 11.2587 | 8.0409 | 1.8746 | 10/128 |
| FP32 | AR | 22.6200 | 1.0000 | 1.0000 | 0.2349 | 128/128, reference |
| FP32 | Native DFlash | 96.3119 | 5.8674 | 4.2578 | 1.0000 | 128/128 |
| FP32 | Five-map AUF | 179.8690 | 11.1088 | 7.9518 | 1.8676 | 128/128 |

Native and AUF match one another on 128/128 trajectories in each precision. FP32's three methods each emit 620,332 total tokens; BF16 AR emits 635,506 and BF16 speculative methods 645,138. Ratios above are throughput ratios; BF16 AR/speculative outputs differ, so those ratios are not identical-output latency comparisons. FP32 agreement holds for this tested cohort and does not prove agreement for arbitrary future inputs.

## Storage locations and audit boundaries

- Local workspace: `/home/yashas/spec_decode`. A local source, manifest or summary does not mean every referenced tensor shard is present locally.
- Turing runtime project root: `/tmp/yashas.kotre/spec_decode` on each compute node.
- Controller-visible node storage: `/scratch/node08/yashas.kotre/spec_decode` and `/scratch/node09/yashas.kotre/spec_decode`. The latest full FP32 outputs and mapper hashes were checked there on 18 September.
- node08 currently exposes project `experiments/`, `model_staging/`, caches and IPC directories; node09 also exposes `diagnostics/`. These are existence checks, not complete new remote storage inventories.
- Older node06/node12 inventories are retained at the end of this document with their original dates. They must not be read as current placement, storage totals or running-job evidence.
- Small Slurm logs for the recent jobs were written to shared-home filenames by earlier submissions. The durable scientific evidence is the project measurement JSON; this audit does not enumerate unrelated home files or other users' directories.
- Credentials/account files are intentionally not opened or reproduced. Environments, caches, vendor trees, binary tensor contents and backups are not recursively analyzed as research source. Symlinks are not traversed.
'''

FOOT = r'''
## Archives, snapshots and reference-only material

- `documentation_archive/`: historical plans, result presentations and agreement wording; use root reports for current navigation. `phase2_plan_before_stop_20260914.md` preserves an earlier plan, not current authorization.
- `node_inventory/`: dated metadata inventories, source snapshots and synchronization manifests for older nodes. `FILES.txt` files enumerate their captured paths; `inventory.json` and `sync_manifest.json` preserve sizes/classification/sync decisions.
- `results_backup/`: dated backups, often duplicates of scientific evidence; not independent repeated experiments.
- Root `FILES.txt`: current local file listing, regenerated during cleanup; historical node-specific listings remain under `node_inventory/`.
- `dflash.pdf`, `relay_spec.pdf`, `exp.pdf`: reference PDFs. `aryama.md` indexes collaborator assets; excluded collaborator experiments must not silently fill canonical five-map tables.
- `wheelhouse/`: retained environment resolution/requirement metadata. Unneeded staging executables and first-party Python/test bytecode caches were removed; installed environments and compilation caches remain intact.
- Root credential/account/username files and editor logs are intentionally omitted from research indexing; no contents were read.

## Paper build and reproducibility map

Phase 1 source is `paper/main.tex`, built via `paper/build.sh`, with `references.bib`, method/result/probe TeX, `generated/`, `figures/`, and copied evidence in `data/`. Phase 2 source/build are `paper/phase2/main.tex` and `paper/phase2/build.sh`, with their own references, generated assets, data, figures and coverage audit. Reader PDFs are `papers/phase1.pdf` and `papers/phase2.pdf`; intermediate `paper/main.pdf` and `paper/phase2/main.pdf` are build products. `papers/phase2_source.zip` and source ZIPs in `paper/` are packaged snapshots, not automatically live mirrors.

`scripts/build_phase_reports.py` builds consolidated report documents; `scripts/report_extensions_20260916.py` handles extension reporting. `papers/markdown_coverage.json`, `papers/mechanistic_coverage.md`, `paper/phase2/result_coverage.json`, and the paper audit files document their own audited snapshots. Later raw results, including the September 18 FP32 comparison, must be explicitly integrated before claiming those PDFs contain them.

## Maintaining this catalogue

`tools/index_research_workspace.py` regenerates this document's local path catalogue and retains the historical inventory appendix. It does not launch jobs, change models, inspect credentials, follow symlinks, or mutate experimental artifacts. The manually curated scientific/remote snapshot sections require a fresh evidence audit when new runs arrive.

`tools/build_directory_structure.py` is now a compatibility entry point for the same safe indexer. The old source-deleting implementation has been removed.

Some root plans and extension introductions still carry historical launch/queued wording. Read the result table and source completion records rather than interpreting those introductions as live scheduler state. This update changes the catalogue, not those scientific reports or job policies.
'''

if __name__ == '__main__':
    main()
