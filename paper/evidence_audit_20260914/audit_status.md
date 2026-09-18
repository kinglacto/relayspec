# Joint evidence audit — 14 September 2026

## Public primary transfer records

The four primary paired-AR campaigns were imported read-only from [RelaySpec](https://github.com/AryamaVMurthy/RelaySpec), revision `69f0e1f70e8c91437f61fb79aa84e9e4eb57118d`. `primary/manifest.json` records the raw snapshot hashes and origin. `audit_primary.py` checks unique complete 500-request cohorts and recomputes each rate from output-token count divided by **summed request seconds**, not decode seconds. All four primary rows reproduce the supplied paper. None of these cohorts exceeds 2,048 output tokens.

| Target / drafter | AR TPS | Source-live TPS | Mapped TPS | Native TPS | Mapped exact / AR |
|---|---:|---:|---:|---:|---:|
| Qwen8B / DFlash |37.3721|121.8097|186.4884|206.5836|117/500|
| Qwen14B / DFlash |22.8810|92.1545|116.8754|—|113/500|
| Qwen8B / EAGLE |36.1464|66.4388|84.9246|94.1220|135/500|
| Qwen14B / EAGLE |22.8803|53.9581|59.1767|66.3946|106/500|

Exact counts use the saved output hashes; these files do not expose token IDs for independently recomputing those hashes. The matching run configs and pinned source hashes are imported. This audit verifies recorded timings, counts and hashes, not every historical numerical disagreement. The primary comparisons describe observed BF16 generation; J/K remain separate exact-output confirmations. `MAIN_PAIRED_AR.json` reports summed-time ratios: those differ from TPS ratios when output lengths differ. Do not interchange them. Older MAIN_RESULT markdown files describe other campaigns and are not the source of this table.

## Our LoRA serving and EAGLE

`audit_lora_outputs.py` audits the full raw request sets linked by the portable deployment result registry. Every checked serving request stays within its domain cap and paired methods receive the same selected domain. However, outputs frequently differ. For the 4B explicit-ID mapper, exact-native counts at clients1/4/8/16/32 are178/185/177/166/170 of384. Thus aggregate serving rates are measured observed-generation throughput; they are not certified equal-work latency ratios or evidence of unchanged task accuracy. All first mismatch positions are retained in `lora_output_audit.json`.

| Standalone EAGLE target/workload | Exact / companion AR | Requests above nominal cap |
|---|---:|---:|
|4B GSM8K|67/128|0|
|4B KiCad|0/128|21|
|4B NanoCoder|6/128|1|
|8B GSM8K|0/128|0|
|8B CodeAlpaca|4/128|1|

The EAGLE cap overshoots require explicit final-block-boundary qualification. Keep raw returned token counts and actual timings. Post-hoc truncation would not produce a correctly timed strict-cap benchmark. These rows cannot substantiate an identical-output or strict-cap algorithm comparison. They remain contextual released-configuration baselines only.

## New T1 completion gates

The first serving gate used compiled mode3, contrary to the intended compilation-off/full-graph protocol. Its eight mapped disagreements are quarantined in `validation_serving_compiled_quarantine`; no large serving pass uses these outputs. The replacement gate uses the existing documented FLASH_ATTN, batch-invariant, full CUDA graph configuration with compilation mode0. Only a separately audited all-arm/concurrency gate can release that full curve. Historical mismatches are not automatically excused as floating-point noise.
