# Mixed-domain T1 cross-transfer fit (math + code + chat)

**Status: prepared, NOT launched.** Every flag in `execution_policy.json` is
`false`. Nothing has been submitted, and nothing on Turing has been written or
changed. The only Turing access was read-only ssh (`ls`, `cat`, `sha256sum`,
`du`, `df`, and `tar -c` to stdout for read-only copies).

This package produces **one** RelaySpec T1 fit: the Qwen3-4B DFlash drafter is
mapped onto the Qwen3-8B target, using a mixed cohort of 16,384 trajectories.
The recipe is the canonical cross-transfer recipe, unchanged:

- Five seeded Xavier 2560×4096 maps, with 52,428,800 trainable parameters.
- Normalized per-stream feature MSE plus fused-context MSE, on the fixed 25%
  prompt+response positions from `dflash_mse25_20260914`.
- Three epochs, which is 6,144 updates.
- AdamW at LR 1e-3, with 5% warmup and then cosine decay. Weight decay is 0 and
  gradients are clipped at 1.
- Global batch 8, split as 2 GPUs × 2 microbatches × 2 accumulation steps. Seed 42.

## Cohort composition (frozen in `data/selection.json`)

| Domain | Count | Source pool (the original fit's subset) | Rollouts | Paired features |
|---|---:|---|---|---|
| NuminaMath | **5,462** | The 16,384 trajectories behind `dflash_phase2_20260913/runs/T1_mse25_n16384_e3_lr0.001`. Manifest: `/home/yashas.kotre/spec_decode/phase2_shared_audit/T1/cohort.json` (sha256 `11f0feab…cdae6`), with the same IDs and order as `dflash_phase2_remaining_20260915/prompts.json`. | Saved `tokens/<id>.json` (`full_ids`, `prompt_length`) on shared home. Qwen3-8B, greedy, non-thinking, response cap 4,096. | **Re-captured in stage (a)** by this package |
| CodeAlpaca | **5,461** | `dflash_matched_domain_20260922/data/frozen/codealpaca_train.json` (selection seed 20260922) | node08 `…/collection/codealpaca/ea3d84ed…/rollouts` | Reused as-is: `…/collection/codealpaca/ea3d84ed…/features`. Collection is released. Features were recaptured 24 Sep by the closed-form package under the same contract key. |
| UltraFeedback chat | **5,461** | `dflash_matched_domain_20260922/data/frozen/chat_train.json` (selection seed 20260922) | node08 `…/collection/chat/ba89d45b…/rollouts` | Reused as-is: `…/collection/chat/ba89d45b…/features` (released) |

**Selection rule.** Within each pool, rows are ranked by ascending
`sha256("20260925-mixed:<domain>:<id>")`. Rows that hit any decontamination
check are removed, and the first N remaining rows are kept. No row was
removed, because the checks found nothing (see below). Manifest items are
ordered globally by this rank, and the trainer then applies its own seed-42
epoch shuffles.

The math share has 7,237,176 tokens in total and 6,625,380 response tokens.
Of its 5,462 responses, 518 hit the 4,096-token cap and 4,944 end with an EOS
token. Its 25% positions total 1,813,220, which is about 120.7 GB of new BF16
features. The reused selected features are 33.0 GB for CodeAlpaca and 89.3 GB
for chat. I checked on node08 that all 5,461 + 5,461 selected pairs are present.

**Why the math cohort is the phase2 one, not `paper_expansion_20260919/collection/T1`.**
That 720 MB rollout folder holds the 27,709 trajectories that E2 newly
generated for subset seeds 43 and 44. Its features were deleted on 23 Sep. It
is not the original fitting subset.

The original T1 subset's historical half-coverage cache,
`dflash_mse50_20260914/cache/prompt_response/T1`, **still exists on node08**
(16,386 files; it was preserved by the 21 Sep cleanup receipt). That cache
came from a different, older capture path (`capture_phase2.py`). The request
was for records in the matched-domain format, so this package re-captures the
math features with the matched-domain capture code. It then uses the half
cache only as an audit cross-check.

## Decontamination (`data/decontamination_report.json`, `passed: true`)

The three full pools (49,152 rows) were checked against 44 evaluation files
plus Spec-Bench, 4,114 rows in total:

- Table 1 T1 workloads, Qwen and Llama renderings: MATH, GSM8K, LiveCodeBench
  and Chat, each with confirmation, development and warmup splits.
- The matched-domain CodeAlpaca publisher-test cohort and chat cohort, in both
  the frozen and source-manifest versions (confirmation, development, warmup).
- The fresh cohorts: MATH, ShareGPT chat and UltraChat chat.
- LongBench: buckets and warmup.
- Spec-Bench, all 480 questions (copied verbatim into
  `data/sources/specbench_question.jsonl`, sha256 `4b6d33e7…fdf04`).

Five match levels were used:

1. Record or source ID.
2. Exact user-text sha256.
3. The matched-domain normalization: NFKC plus whitespace collapse. It
   reproduces every stored `normalized_prompt_sha256` in the matched cohorts.
4. Aggressive normalization: casefold, remove the math answer-format suffix,
   and drop all non-alphanumeric characters.
5. Exact Qwen prompt token IDs.

For Spec-Bench only, a sixth check looks for normalized substring containment
in either direction (40 or more characters).

**Result: zero hits at every level, for every eval set, in all three pools.**
So no row was excluded and the selected cohort has 0 contaminated rows.

Positive controls confirm the matcher does flag known duplicates:

| Control | Detected |
|---|---:|
| Phase-2 chat confirmation vs matched chat confirmation (same prompts, different IDs) | 128/128 |
| Spec-Bench first turns embedded in wrapper text, caught by the containment check | 425/425 |
| MATH confirmation with the suffix stripped, caught by the aggressive check | 128/128 |

## Code reuse (sha256-pinned, unchanged)

`data/pins.json` pins 26 reused files: the canonical code, `sampling.py`,
`interfaces.py`, the T1 config, upstream DFlash, and the released cohorts and
releases. `common_mixed.verify_pins()` re-hashes them before every stage. On
25 Sep all 26 were also re-hashed on node08 scratch and were byte-identical.

| Stage | Entry point | What is reused unchanged |
|---|---|---|
| (a) capture | `capture_math.py` | `paper_expansion_20260919/collect_missing.capture()`, called exactly as `dflash_matched_domain_20260922/run_collection.py` calls it. The contract has the same fields and artifact set. The records have the identical format `{id, features BF16 N×20480 / N×12800, positions, fingerprint}`. |
| (b) manifest | `build_manifest.py` | The item format of `build_fit_manifest.py` / `build_repeat_fit_manifests.py`. |
| (b) fit | `fit_mixed.py` | `paper_expansion_20260919/fit_cross.py`. As in `fit_matched.py`, only `HERE`, `execution_guard` and `source_hashes` are rebound. |
| (c) export audit | `export_validate.py` | `audit_exports.check_weight()`: an exact FP32-compose then BF16 match. |
| (c) load smoke | `eval_smoke.py` | `paper_expansion_20260919/evaluate.py main()`, rebound as in `fresh_cohort_20260925/fresh_eval.py`. Only `--preflight --timing-smoke` is allowed. |

Package-local helpers:

- `prepare_cohort.py`: selection and decontamination (already run).
- `pin_sources.py`.
- Audits: `audit_capture.py`, `audit_fit.py`, `audit_export.py`.
- `write_release.py`: writes the manual receipts.
- `render_jobs.py`.
- `build_archive.py`.
- The `submit_*.sh` scripts.

The math-only step that differs from run_collection is the **import**: no rollout
generation occurs. `capture_math.py` copies each saved trajectory into
`rollouts/<stem>.json` with the fields `capture()` reads. Before that, it
verifies five things:

- The pinned file sha256.
- The historical token hash.
- The length.
- The pinned prompt IDs.
- The runtime non-thinking template.

A local CPU dry run on read-only copies of all 5,462 selected token files
passed with 0 anomalies (`data/preparation_checks.json`).

## Stages, gates and launch order

Every job runs on node08 under account `priyesh.shukla`, partition `u22`, qos
`high`. Each job extracts `/home/yashas.kotre/spec_decode/mixed_fit_t1_20260925.tar`
into `/tmp/yashas.kotre/spec_decode`. Every member of that archive lives under
this package, so extraction cannot touch another package. CPU jobs use
`--cpus-per-task=2` and request no GPU. Logs and audit copies go to
`/home/yashas.kotre/spec_decode/mixed_fit_logs/`. Jobs are strictly chained,
so the package holds at most 2 GPUs at any time.

| # | Human step (local) | Submit on login node | Jobs (GPUs, time limit) | Gate for the next step |
|---|---|---|---|---|
| 1 | Set `capture_preflight_authorized=true`. Run `build_archive.py --stage a_preflight`. Copy the tar to `~/spec_decode/`. | `submit_a_preflight.sh` | a1 bounded capture: 6 length-stratified records incl. a 4,096 cap (1, 30 min). a2 audit (CPU, 30 min). | Review `capture_preflight_audit` (decoded rows, half-cache cross-check). `write_release.py --stage capture` produces `capture_math_<key>_release.json`. |
| 2 | Set `capture_authorized=true`, rebuild (`a_full`), copy. | `submit_a_full.sh` | a3 full capture, 5,462 records, resumable (1, 180 min). a4 audit (CPU, 120 min). | `--stage capture_full` produces `capture_math_<key>_full_release.json`. |
| 3 | Set `fit_preflight_authorized=true`, rebuild (`b_preflight`), copy. | `submit_b_preflight.sh` | b1 manifest plus 2-update fit (2, 30 min). b2 audit (CPU, 30 min). | `--stage fit` produces `T1_subsetmixed_20260925_fivew_release.json` (fit_cross's own gate). |
| 4 | Set `fit_authorized=true`, rebuild (`b_full`), copy. | `submit_b_full.sh` | b3 6,144-update fit (2, 90 min). b4 audit (CPU, 30 min). | `--stage export` produces `export_validation_<contract>_release.json`. |
| 5 | Set `export_validation_authorized=true`, rebuild (`c`), copy. | `submit_c.sh` | c1: exact export audit, then mapped and AR 4-prompt smokes for math and chat (1, 60 min). c2 audit (CPU, 20 min). | `--stage final` produces `mixed_export_<sha>_release.json` for downstream evaluation. |

**Audits by stage.**

- **(a) capture:** contract and folder key; `full_ids = prompt + output`;
  historical hash; stem. Both sides present; ID and fingerprint. Positions
  equal to the canonical selection and identical between target and source.
  Shape (N×20480, N×12800), BF16, finite. Payload keys, dtype, ndim and width
  identical to a released matched-domain CodeAlpaca pair. For each record's
  quarter positions, the audit checks they are contained in the historical
  half cache and reports the relative feature error for manual review.
- **(b) fit:**
  - Manifest: composition 5,462/5,461/5,461; IDs equal to the selection;
    every path present; per-domain contracts.
  - Features: 16 representative pairs per domain. Their payload format must be
    identical across domains.
  - Training: every logged loss finite and the update count reached.
    Trainable count equal to 52,428,800.
  - Export: frozen fusion equal to the source fc; an export with a single BF16
    `fc.weight` of 2560×20480; a CPU re-fold of the maps.
- **(c) export:** the exact BF16 fold check on GPU; export.json schema equal to
  the matched-domain export; the mapped smoke loads the recorded sha256; and
  the mapped outputs are compared token-for-token with the AR outputs. Any
  mismatch is reviewed manually.

## Estimates

Rates are taken from node08 runs. The matched-domain T1 recapture took about
28 min for CodeAlpaca (about 5.6M tokens) and about 56 min for chat (about
15.1M tokens), on 1 GPU each, including hashing and model loads. The matched
T1 fits took 6.3 min (CodeAlpaca) and 11.2 min (chat), and the E2 T1 math
fits about 16.5 min, on 2 GPUs.

| Stage | Expected wall | Expected GPU-h | Walltime cap (GPU-h if hit) |
|---|---:|---:|---:|
| a1 capture preflight | 5–10 min | 0.1–0.15 | 30 min (0.5) |
| a3 full math capture, 7.24M tokens | 30–45 min | 0.5–0.75 | 180 min (3.0) |
| b1 fit preflight | 3–6 min | 0.1–0.2 | 30 min (1.0) |
| b3 full fit, about 243 GB features per epoch | 10–20 min | 0.35–0.65 | 90 min (3.0) |
| c1 export audit plus 4 smokes | 15–25 min | 0.25–0.4 | 60 min (1.0) |
| **Total GPU** | **about 1.2 h compute** | **about 1.3–2.2** | **8.5 worst case** |

The CPU audits add about 1 h of wall time. Queue waits and the five manual
reviews come on top. This work counts against the ACTIVE
`turing_budget.json` reservation "Spec-Bench T1 evaluation + mixed-data T1 fit"
(14 GPU-h); this package did not edit the ledger. New disk use is about 121 GB
on node08 scratch, which has 9.2 TB free.

## Future export

- Path (node08):
  `/scratch/node08/yashas.kotre/spec_decode/experiments/mixed_fit_t1_20260925/fits/T1_subsetmixed_20260925_fivew/export/overrides.safetensors`
- Repo-relative:
  `experiments/mixed_fit_t1_20260925/fits/T1_subsetmixed_20260925_fivew/export/overrides.safetensors`
- Alongside it: `export.json` in the matched-domain schema, `interface.pt` and
  `summary.json`.
- Load it with the canonical evaluator:
  `evaluate.py --pair T1 --task … --method mapped --checkpoint <that path>`,
  or with any wrapper that rebinds `HERE`.
- sha256: **not yet produced.** `export_validate.py` records it in
  `audits/export_record.json` (on node08 and in the logs directory), and
  `write_release.py --stage final` names the release after it.

## Uncertainties and blockers

- **Authorization.** The user froze new launches at about 10:40 IST on 25 Sep.
  Every flag is false, and the user must explicitly release each stage.
- **Premise correction.** The original math-cohort features were not deleted.
  The half cache is intact. The deleted T1 features were E2's seed-43/44
  collection and the matched T1 tensors, and the matched ones were already
  recaptured on 24 Sep. The recapture is kept for exact format identity. The
  half cache is used only as a cross-check, and its relative error may be
  nonzero because the capture path differs.
- **Unaudited recapture.** The reused CodeAlpaca and chat tensors are the
  24 Sep recaptures under the original released contract keys. No
  matched-domain audit covers the recaptured files specifically. Stage (b)'s
  audit samples 16 pairs per domain, which is the matched repeat-fit
  standard.
- **Finish reasons.** Math finish reasons are derived from the final token
  (EOS or not), because the historical token files do not store vLLM's
  `finish_reason`. The fitting data does not use this field.
- **Fold precision.** The CPU re-fold in `audit_fit.py` allows rare BF16
  rounding differences between CPU and GPU. The exact check runs on GPU in
  stage (c).
- **Timing estimates.** These assume node08 GPU and filesystem throughput like
  the 24 Sep runs. The capture is resumable if the wall limit is hit.
- **Same-day deadline.** The total critical path, including five manual
  reviews, is about 3–5 h if node08 GPUs are free.
