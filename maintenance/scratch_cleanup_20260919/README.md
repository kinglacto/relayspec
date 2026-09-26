# Turing cleanup — 19 September 2026

User-authorized removal of unrelated projects from the user-owned home and scratch directories. No GPU jobs were launched or cancelled.

197 explicitly selected files/directories were deleted successfully; the executor reported no deletion errors. The full path/reason manifest is `deletion_plan.json`; individual outcomes are in `deletion_result.json`.

All accessible `spec_decode` scratch trees have exactly unchanged allocated sizes. The home project grew only by the cleanup audit artifacts. The shared `opsd/.venv`, its underlying Python interpreter, relevant shared caches/wheels, credentials and account configuration were preserved. Python and the installed Torch package remain present.

## Measured remaining usage

“Your files” is allocated space reported by `du` for the user directory. Free space is reported by `df` for the containing filesystem; it is not a personal GPU/storage allocation. Measurements are in `after_usage.jsonl`.

| Location | Your files (GiB) | Filesystem free (GiB) | Status |
|---|---:|---:|---|
| `/home/yashas.kotre` | 22.291596 | 27.64 | Measured |
| `/scratch/node01/yashas.kotre` | 0.000023 | 13036.71 | Measured |
| `/scratch/node02/yashas.kotre` | 0.000023 | 12788.41 | Measured |
| `/scratch/node03/yashas.kotre` | 0.000023 | 13936.58 | Measured |
| `/scratch/node04/yashas.kotre` | 0.000023 | 13253.66 | Measured |
| `/scratch/node05/yashas.kotre` | 0.000023 | 12996.28 | Measured |
| `/scratch/node06/yashas.kotre` | 2286.518990 | 9973.88 | Measured |
| `/scratch/node07/yashas.kotre` | 518.729885 | 9420.58 | Measured |
| `/scratch/node08/yashas.kotre` | 3618.664799 | 10454.47 | Measured |
| `/scratch/node09/yashas.kotre` | 5105.153011 | 8989.72 | Measured |
| `/scratch/node10/yashas.kotre` | 26.661114 | 9551.33 | Measured |
| `/scratch/node11/yashas.kotre` | 0.000027 | 12135.34 | Measured |
| `/scratch/node12/yashas.kotre` | Unknown | 12563.56 | Filesystem I/O error; no deletion attempted |
| `/scratch/node13/yashas.kotre` | 0.000023 | 12658.87 | Measured |
| `/scratch/node14/yashas.kotre` | 0.000023 | 8179.43 | Measured |
| `/scratch/node15/yashas.kotre` | Unknown | Unknown | Unavailable from login node; no deletion attempted |
| `/scratch/node16/yashas.kotre` | Unknown | Unknown | Unavailable from login node; no deletion attempted |
| `/scratch/node17/yashas.kotre` | Unknown | Unknown | Unavailable from login node; no deletion attempted |
| `/scratch/node18/yashas.kotre` | Unknown | Unknown | Unavailable from login node; no deletion attempted |

Accessible user-directory usage decreased by **526.82 GiB**. Summed per-item deletion sizes are higher because separate `du` calls can count shared hard-linked data repeatedly; the before/after directory comparison is used here. Filesystem free-space changes can also include other users’ activity.

## Access limitations

Node12 returned an I/O error for the user folder, although filesystem free space was readable. Nodes15–18 were not mounted at the controller paths. Direct SSH to node15 and node18 was denied without an active allocation; node16 and node17 were unreachable. These locations are unverified, not empty. No allocation was launched to bypass this limitation.

## Remaining shared infrastructure

Some paths retain the old `opsd` name because RelaySpec uses the Python environment there, or because they contain shared download/compiler caches. Those names do not indicate that the old experiment outputs were retained. Unrelated OPD/bilevel/L2/reranker/retail/coursework project files selected in the manifest were removed.
