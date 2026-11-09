# X3 dev tau: EAGLE-3 learning-rate sweep (Qwen3-4B), 64 L1 dev prompts per target

tau = pooled accepted tokens / verification steps over the 64 dev prompts (`--workers 2 --worker 0` rows; Modal cells pool the 8 even shards of `--workers 16`, whose union is the same 64 prompts). **Bold** = best LR per kind (row) for that target / for the geometric mean. Source tag after each value: T = Turing (node09, L40S), M = Modal (L40S). Every measurement export_sha256 equals its eval release; every cell has exactly the 64 dev group ids.

## GSM8K (math)

| kind | lr 3e-5 | lr 1e-4 | lr 3e-4 | lr 1e-3 | lr 3e-3 | best LR |
|---|---|---|---|---|---|---|
| maps | 5.328 T | 5.597 T | **5.655 T** | 5.425 T | 5.134 T | 3e-4 |
| direct | 5.301 T | 5.647 T | **5.718 T** | 5.508 T | 5.179 T | 3e-4 |

## NanoCoder

| kind | lr 3e-5 | lr 1e-4 | lr 3e-4 | lr 1e-3 | lr 3e-3 | best LR |
|---|---|---|---|---|---|---|
| maps | 5.432 T | **5.629 T** | 5.454 T | 5.380 T | 4.556 T | 1e-4 |
| direct | 5.468 T | **5.683 T** | 5.660 T | 5.568 T | 4.684 M | 1e-4 |

## KiCad

| kind | lr 3e-5 | lr 1e-4 | lr 3e-4 | lr 1e-3 | lr 3e-3 | best LR |
|---|---|---|---|---|---|---|
| maps | 7.172 M | 7.419 M | 7.492 M | **7.520 M** | 7.427 M | 1e-3 |
| direct | 7.213 M | 7.457 M | **7.600 M** | 7.548 M | 7.444 M | 3e-4 |

## Geometric mean over the 3 targets

| kind | lr 3e-5 | lr 1e-4 | lr 3e-4 | lr 1e-3 | lr 3e-3 | best LR |
|---|---|---|---|---|---|---|
| maps | 5.921 | **6.160** | 6.136 | 6.032 | 5.580 | 1e-4 |
| direct | 5.935 | 6.208 | **6.265** | 6.140 | 5.652 | 3e-4 |

## Provenance per cell

| arm | target | tau | source | Turing (rows, complete, sha ok) | Modal (shards, rows, sha ok) |
|---|---|---|---|---|---|
| maps_lr3e-5 | math | 5.328 | Turing | 64, True, True | - |
| maps_lr3e-5 | nanocoder | 5.432 | Turing | 64, True, True | - |
| maps_lr3e-5 | kicad | 7.172 | Modal | - | 8/8, 64, True |
| maps_lr1e-4 | math | 5.597 | Turing | 64, True, True | - |
| maps_lr1e-4 | nanocoder | 5.629 | Turing | 64, True, True | - |
| maps_lr1e-4 | kicad | 7.419 | Modal | - | 8/8, 64, True |
| maps_lr3e-4 | math | 5.655 | Turing | 64, True, True | - |
| maps_lr3e-4 | nanocoder | 5.454 | Turing | 64, True, True | - |
| maps_lr3e-4 | kicad | 7.492 | Modal | - | 8/8, 64, True |
| maps_lr1e-3 | math | 5.425 | Turing | 64, True, True | - |
| maps_lr1e-3 | nanocoder | 5.380 | Turing | 64, True, True | - |
| maps_lr1e-3 | kicad | 7.520 | Modal | - | 8/8, 64, True |
| maps_lr3e-3 | math | 5.134 | Turing | 64, True, True | - |
| maps_lr3e-3 | nanocoder | 4.556 | Turing | 64, True, True | - |
| maps_lr3e-3 | kicad | 7.427 | Modal | - | 8/8, 64, True |
| direct_lr3e-5 | math | 5.301 | Turing | 64, True, True | - |
| direct_lr3e-5 | nanocoder | 5.468 | Turing | 64, True, True | - |
| direct_lr3e-5 | kicad | 7.213 | Modal | - | 8/8, 64, True |
| direct_lr1e-4 | math | 5.647 | Turing | 64, True, True | - |
| direct_lr1e-4 | nanocoder | 5.683 | Turing | 64, True, True | - |
| direct_lr1e-4 | kicad | 7.457 | Modal | - | 8/8, 64, True |
| direct_lr3e-4 | math | 5.718 | Turing | 64, True, True | - |
| direct_lr3e-4 | nanocoder | 5.660 | Turing | 64, True, True | - |
| direct_lr3e-4 | kicad | 7.600 | Modal | - | 8/8, 64, True |
| direct_lr1e-3 | math | 5.508 | Turing | 64, True, True | - |
| direct_lr1e-3 | nanocoder | 5.568 | Turing | 64, True, True | - |
| direct_lr1e-3 | kicad | 7.548 | Modal | - | 8/8, 64, True |
| direct_lr3e-3 | math | 5.179 | Turing | 64, True, True | - |
| direct_lr3e-3 | nanocoder | 4.684 | Modal | - | 8/8, 64, True |
| direct_lr3e-3 | kicad | 7.444 | Modal | - | 8/8, 64, True |

## Parity checks (Modal vs Turing, same L40S class, greedy, deterministic)

| check | rows compared | output_ids identical | (accepted, steps) identical | tau Modal | tau Turing |
|---|---|---|---|---|---|
| maps_lr1e-3 gate export, math dev (unsharded) | 64 | 64 | 64 | 3.7380 | 3.7380 |
| maps_lr3e-5 kicad (8 Modal shards vs partial Turing node08 part0) | 16 | 16 | 16 | 7.3979 | 7.3979 |

Modal side: every one of the 88 shard containers re-created its export by splicing the released fc.weight bytes into the
gate-export template and asserted the full-file sha256 equals the eval release's export_sha256 before evaluating
(run_meta checks.export_sha256); x3_eval.py checks it again, and each measurement's export_sha256 equals the release.
Turing node09 measurements were copied read-only to turing_ref/node09/ (rsync), node08 partial kicad to turing_ref/node08/.
Table built by `python3 modal_setup/x3_dev/x3_tables.py --full modal_setup/x3_dev/X3_TABLE.md`.
