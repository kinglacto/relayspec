# Temperature-1 AR for the Table 2 LoRA targets (2026-09-26)

Adds a sampled (T=1) autoregressive baseline for the five LoRA-fine-tuned targets of ICLR_v2 Table 2
(`tab:main`), so the T=1 stack can report speedups over AR as well as over the unadapted drafter.
Authorized by the user at ~01:15 IST ("launch all those AR passes"; "2 GPU's only").

- `ar_eval.py`: thin wrapper around the unchanged canonical `paper_expansion_20260919/evaluate.py`
  (`--method ar --temperature 1`); outputs and releases live in this folder.
- Per cell: one bounded 8-prompt preflight, then one full 128-prompt timing pass 0 (the T=0 AR rows of
  Table 2 are also single passes). node08, 1 GPU per job.
- GPU limit (01:34 IST: raised by the user to 3 GPUs; the KiCad full run then got its own lane): the jobs are chained with `afterany` dependencies into the two running T=1 domain lanes
  (preflights after `t1d-T2_chat_chat20260924-p0`, job 38057), so at most 2 GPUs are used in total.
- Jobs unpack the package archive into a staging folder and atomically rename changed files into place
  (avoids the half-extracted-file failure of `t1d-T2_codealpaca_ca20260922-p0`, job 38115).
- Flow: `make_jobs.py` -> `build_archive.py --stage preflight` -> preflights -> `audit_preflights.py <dir>`
  -> set `evaluation_authorized` -> `build_archive.py --stage full` -> full jobs -> `aggregate.py <dir>`.
- Budget: 5 GPU-h reserved in `turing_budget.json`.
