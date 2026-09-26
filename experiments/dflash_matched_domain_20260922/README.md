# Matched-domain cross-transfer datasets

**Status: complete for T1 CodeAlpaca and Chat.** Six fits and 18 mapped timing
passes are complete. The final report is
[matched_domain_robustness.md](../../matched_domain_robustness.md), the
scientific log is
[2026-09-23_dflash_matched_domain_robustness.md](../../experiment_logs/2026-09-23_dflash_matched_domain_robustness.md),
and the authoritative aggregate is
[`results/robustness_summary.json`](results/robustness_summary.json). No T2/T4
same-domain result was completed.

This directory prepares the two domain-matched controls requested for the
cross-model DFlash study:

| Domain | Fitting source | Held-out source | Pinned revision |
|---|---|---|---|
| Chat | `openbmb/UltraFeedback` `sharegpt.jsonl` | Existing fixed UltraFeedback confirmation cohort | `40b436560ca83a8dba36114c22ab3c66e43f6d5e` |
| Code | `HuggingFaceH4/CodeAlpaca_20K` publisher train split | Publisher test split | `798c567f69c8f4b12fc191015e59ee34e9afe00d` |

“Matched” means the mapper-fitting prompts and evaluation prompts come from
the same dataset family. They are never the same examples. Source IDs,
normalized prompt hashes, and family-specific tokenized prompt hashes must be
disjoint before a manifest is released.

The source prompt is used verbatim as a single user turn. Qwen and Llama then
apply their pinned nonthinking chat templates. No source answer is used as a
training label: the target model generates the saved rollout, and the mapper
is subsequently fitted to paired target/source features on that rollout.

## Fixed experiment contract

- Fitting examples: 16,384 per domain.
- Confirmation evaluation: 128 prompts per domain.
- Development prompts: 128 per domain, never used for the headline result.
- Warmup prompts: 4 per domain.
- Maximum fitting-prompt length: 1,024 tokens under **both** pinned Qwen and
  Llama tokenizers.
- Maximum heldout-prompt length: 3,056 tokens under both tokenizers, matching
  the existing Phase 2 workload contract. Prompts are never truncated.
- Training response cap: 4,096 tokens.
- Evaluation response cap: 2,048 tokens.
- Selection seed: 20260922.
- Llama template date: `22 Sep 2026`, passed explicitly rather than read from
  the wall clock.

The Code confirmation set reuses the source-test indices in the historical
NanoCoder evaluation, but drops its NanoCoder-specific system message. This
keeps the publisher prompt strings and prior source-test cohort fixed while
using the cross-transfer study's user-only prompt contract. Chat reuses the
existing Phase 2 warmup/development/confirmation IDs exactly.

## Workflow

1. Download or locate the pinned sources:

   ```bash
   python download_sources.py --output-root /scratch/$USER/relayspec_matched_sources
   ```

2. Build source-level candidates and held-out splits:

   ```bash
   python prepare_datasets.py \
     --ultrafeedback /scratch/$USER/relayspec_matched_sources/ultrafeedback/sharegpt.jsonl \
     --output data/source_manifests
   ```

3. On a node containing both pinned model/tokenizer families, bind token IDs,
   enforce the shared 1,024-token limit, and freeze the 16,384-example cohort:

   ```bash
   python bind_and_validate.py \
     --source data/source_manifests \
     --output data/frozen \
     --qwen-tokenizer /path/to/pinned/qwen/tokenizer \
     --llama-tokenizer /path/to/pinned/llama/tokenizer
   ```

4. Inspect `data/frozen/audit_samples.json` and every entry in
   `data/frozen/disagreements.json`. Record the audit with:

   ```bash
   python bind_and_validate.py --record-manual-audit data/frozen \
     --auditor NAME --note "WHAT WAS CHECKED"
   ```

No generation, feature extraction, fitting, or evaluation launcher should
accept these manifests until `release_receipt.json` records zero unresolved
disagreements and a completed manual audit.

## Robustness repeats

The robustness extension keeps the 128 confirmation prompts fixed and changes
only the deterministic selection of 16,384 fitting prompts. Selection seeds
are `20260922`, `20260923`, and `20260924`; model initialization, optimizer
shuffle, target rollout generation, and position sampling retain seed 42.
Every checkpoint uses the same five-map, 25% prompt-plus-response MSE recipe
and is measured in three independent timing passes. The original checkpoint's
existing full pass is pass 0, so only passes 1 and 2 are newly executed.
AR and native-DFlash controls are immutable reused measurements.

The four completed T1 matched-domain feature-tensor directories were deleted
on 23 September after fitted artifacts and rollout provenance were verified.
The raw rollout siblings, manifests, checkpoints, exports, measurements, and
results remain. The tensors can be regenerated from those preserved rollouts;
see the [cleanup receipt](../../maintenance/cache_cleanup_20260923/README.md).

The eligible pools are finite, so these are overlapping training-subset
repeats rather than independent corpora. Exact intersections and Jaccard
indices are recorded in `data/seed_extension/overlap_report.json`. Only the
union of examples absent from the original subset receives new rollout and
feature collection; an overlapping example reuses its immutable original
paired feature record because rollout seed and token-position selection are
functions of the example's fixed token sequence, not its subset membership.
