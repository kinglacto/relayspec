# Joint-paper evidence audit

14 September 2026. This is a read-only source/timing/output audit, not a new GPU experiment.

- `shared_manifest.json`: source mount paths, SHA-256, byte counts and local snapshot paths for87 explicitly shared files. No weights or feature tensors copied.
- `shared/`: bounded RelaySpec source, recipe, selection and request-output snapshots from the authorized node07 share. The stored source files are evidence, not executed code.
- `audit_shared.py`: reproduces the bounded read-only snapshot collection through Turing. It does not load checkpoint pickle files or follow paths outside the authorized share.
- `reconcile.py`: recomputes standalone pooled and mean-request TPS and full saved-token agreement. Uses local snapshots plus our original LoRA raw measurements. Asserts unique request IDs per cohort/method.
- `reconciled_metrics.json`: full precision results and hashes of all request files used in the calculation. Includes native agreement, AR agreement, token/counter totals and cap checks.
- `metrics.md`: short readable rendering; `0/0` means no matching reference was present, not failed agreement.
- `phase2_before_joint_plan.md`: preserves the superseded plan.

The raw family benchmark summaries expose decode-only TPS; the audit uses each request's `request_seconds` and reproduces the supplied paper's end-to-end numbers. The primary MATH-500/short-record EAGLE results are not in this snapshot: their source provenance remains an explicit publication task. An audited subset is not an audit of every table in the supplied PDF.

No existing experimental result file is overwritten by these audit scripts. CPU aggregation is deterministic for the retained source files. A model-output agreement check is not an audit of answer quality or train/test contamination.
