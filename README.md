# Speculative decoding: adapter and cross-model transfer

## Read the results

For a current end-to-end handoff covering both phases, the completed E2 paper
expansion, the T1/T2/T4 matched-domain extensions, pending work, and scratch
dependencies, start with [context.md](context.md).

| Study | Results | Mechanistic analysis | Paper |
|---|---|---|---|
| Phase 1: target-LoRA adaptation | [Phase 1 results](phase1_results.md) | [Phase 1 probes](phase1_probe.md) | [Phase 1 PDF](papers/phase1.pdf) |
| Phase 2: cross-model transfer | [Phase 2 results](phase2_results.md) | [Phase 2 probes](phase2_probe.md) | [Phase 2 PDF](papers/phase2.pdf) |

Later results have separate records: [MLP/EAGLE Phase 1](new_phase1.md),
[MLP/EAGLE Phase 2](new_phase2.md), [EAGLE AUF](eagle_auf_results.md),
[small-data scaling](small_scaling.md), and
[all expansion results](expansion_results.md), including matched-domain
cross-transfer controls. Check the
evidence dates before assuming a previously built PDF includes a later
experiment.

## Find the implementation and artifacts

- [Directory catalogue](directory_structure.md): code, data, measurements, model
  locations and paper build files.
- [Experiment coverage audit](maintenance/repository_cleanup_20260918/coverage.md):
  local code/evidence counts and remote node locations for every retained family.
- [Study-to-code map](maintenance/repository_cleanup_20260918/study_provenance.md):
  Phase 1 and Phase 2 reports paired with implementation and evidence collections.
- [Cleanup and preservation record](maintenance/repository_cleanup_20260918/README.md):
  exactly what was removed, recovered or left unresolved.

`experiments/` retains dated run directories because launch scripts, imports,
source hashes and saved outputs refer to those paths. Old names do not imply
unused code. The original cross-size collection is
[`experiments/dflash_cross_size/`](experiments/dflash_cross_size/); the early LoRA
collection is [`experiments/dflash_lora/`](experiments/dflash_lora/).

Training checkpoints, rollouts and feature tensors may be remote-only under the
user's `spec_decode` project on Turing. An indexed filename or a summary does not
establish that every tensor shard remains readable. The September 18 audit found
node12 I/O errors; its uncertain artifacts were left untouched.

## Maintain the catalogue

```bash
python3 -B tools/index_research_workspace.py
python3 -B tools/audit_research_artifacts.py
```

These commands do not launch experiments. Adding `--remote` to the second command
refreshes read-only metadata from accessible project roots. Experiment launch
rules remain in [research_operating_policy.md](research_operating_policy.md) and
[usage_guide.md](usage_guide.md); these maintenance commands grant no GPU authorization.

## Recreate the software environment

See [ENVIRONMENT.md](ENVIRONMENT.md) for the complete installed package list, separate EAGLE overrides, wheel provenance and installation instructions.
