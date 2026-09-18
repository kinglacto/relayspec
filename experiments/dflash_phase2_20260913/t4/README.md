# T4 cross-tokenizer preflight and launch contract

T4 reuses a Qwen3-4B DFlash drafter with a Llama-3.1-8B-Instruct target. This directory is its explicit cross-tokenizer implementation; the generic identical-vocabulary phase2 runner is not applicable. Full jobs have **not** been launched. Consult `readiness.json` for the completed gate and `results/validation/` for raw evidence.

## What runs

Five independent, bias-free maps have shape $W_i\in\mathbb{R}^{2560\times4096}$. With the original frozen Qwen fusion $F=[F_1,\ldots,F_5]$, the context is $\operatorname{RMSNorm}(\sum_i F_i W_i h_i^{\mathrm{Llama}})$. There are **52,428,800 trainable parameters**. The Qwen draft body, fusion normalization, embedding and output head stay frozen. At export, fold the maps into $[F_1W_1,\ldots,F_5W_5]$; no source target-model forward pass occurs during deployment.

The source and target tokenizers differ. Training selects proven common text-prefix boundaries: target positions supply Llama context; Qwen token sequences supply the clean anchor and labels. At inference, retokenize the committed target prefix for the source anchor, draft a Qwen token chunk, then decode/re-encode that **sequence** into Llama proposals. The Llama target verifies every proposed token with the upstream greedy accept/reject and cache rollback loop. Short proposal buffers are filled with target EOS proposals, which also require verification. This is not a singleton vocabulary lookup.

`generation.py` is a **custom Transformers port**, built from the pinned upstream DFlash generator with only proposal construction changed. It is not an official DFlash heterogeneous-vocabulary option. Full-prefix/chunk conversion overhead is inside the timed call. This prototype does not establish an optimized continuous-batching serving implementation.

## Pinned sources and reusable data

- Co-author snapshot: `t4_source.tar.gz`, unpacked into `upstream/`; provenance is the shared `yashas-handoff-20260912/control` tree. Bridge, alignment, cross-block wrapper and objective files match commit `8b880fb4a05e9ff3bcd3bfd190a5540aad900006` byte-for-byte; see `source_verification.json`.
- Qwen3-4B target: revision `1cfa9a7208912126459214e8b04321603b3df60c`; its draft: `b74e3a329c4d963783143b1e970d95b002be72bd`.
- Llama target is the existing `unsloth/Llama-3.1-8B-Instruct` snapshot `4699cc75b550f9c6f3173fb80f4703b62d946aa5`, not an assumed interchangeable new download. Native Llama draft weights SHA256: `738b12235328a8f3323b69e7d56bb7847c70908481fb86a209d12ca9d6cc1f3c`.
- Saved Llama-generated training cohort: 4,096 unique records, 64 chunks, response cap4,096, greedy generation, seed42; source `handoff-transfer-20260911/cross-full4096/`. Rollouts and alignment metadata are staged on node09. All chunk metadata hashes match the saved index. No exact training group-ID overlap with the four confirmation sets. This is an ID-level check, not a semantic deduplication claim.
- Target taps `[1,8,15,22,29]`; source taps `[1,9,17,25,33]`, using Transformers post-block `hidden_states[layer+1]`. Qwen mask151669. Native Llama mask128002. The native Llama checkpoint was pretrained at block10; our comparison uses block16, an explicit deviation.
- Full Transformer prefill reconstruction remains a **queued-stage preparation cost**, not new rollout generation. Target context is saved densely once and shared; source reference features are saved only at the chosen32 MSE boundaries per record. Preflight caches are separate from full caches.

## Full training recipe

The scientific three-loss comparison starts **all five-W arms from identical seed42 rectangular Xavier maps**. The co-author's already-MSE-trained initializer is retained only as a reproduction diagnostic, not a hidden warm start. Its cost/results are not folded into the new fresh-initialization ablation.

All five-W arms use the same4,096 records, one epoch, global batch8, 512 updates, AdamW LR1e-4, zero weight decay, clip1, 5% warmup/cosine. AUF and CE sample32 eligible source-label blocks per record, block16 with15 prediction positions, using the same seeded sampler. MSE selects up to32 shared-prefix boundaries per record. It uses hidden supervision rather than token blocks, so these are matching position budgets, not matching supervised-token counts or training cost. Short records may have fewer eligible positions.

For valid source label $y_{bj}$, let $\ell_{bj}=-\log q_{bj}(y_{bj})$ and mask $m_{bj}$. AUF retains the first error and drops subsequent positions:

$$s_{bj}=\operatorname{stopgrad}\!\left[\prod_{k<j}\mathbf{1}\{\arg\max q_{bk}=y_{bk}\}\right],\qquad L_{\mathrm{AUF}}=\frac{\sum_{b,j}m_{bj}s_{bj}\ell_{bj}}{\sum_{b,j}m_{bj}s_{bj}}.$$

Invalid/padded positions do not break the prefix; the clean anchor is excluded. This is a **source-token surrogate**, not literally the accepted Llama-token length. Decaying CE uses pinned SpecForge's DFlash objective, block16 decay gamma7; ordinary unweighted CE was additionally exercised as a compatibility check but is not an extra mandatory full arm.

MSE is the record-balanced mean of relative layer error plus relative normalized fused-context error. For $R(a,b)=\|a-b\|_2^2/(\|b\|_2^2+10^{-6})$, its per-boundary term is $\frac15\sum_i R(W_i h_i^t,h_i^s)+R(\operatorname{RMSNorm}(FWh^t),\operatorname{RMSNorm}(Fh^s))$; the archived `relative_error` implementation uses additive epsilon1e-6. No source-token IDs are fed to Llama or target-token IDs to Qwen.

Native Llama body-only controls use rank128, alpha256, zero dropout, Q/K/V/O and gate/up/down projections, frozen fusion, same records/epoch/optimizer and32 anchors, under AUF/decay. Their supervision is naturally in Llama tokens; it is not identical to the cross-tokenizer source-label grid.

## Checks and interpretation

-18 upstream bridge/alignment/block tests pass, including tokenizer boundary, proposal padding, request-history and malformed-state cases.
-8 representative saved trajectories spanning short to long were reconstructed with Transformers for both models; sampled cached alignments matched actual tokenizers. Each loss completed a finite forward/backward/update/export check.
-Exported mappers, native DFlash and both body controls were exercised on8 development requests: short/long examples from math, GSM, code and chat. These64-token checks are functional checks, not paper speed measurements.
-The original co-author vLLM bridge additionally reproduced4/4 exact AR outputs and finish reasons on one development request per workload. This is a small invariant-profile reproduction, not a peak-performance claim.
-Transformer BF16 comparisons are not universally bitwise identical. `results/validation/numerical_audit.json` records each first divergence and target logits; the native control exhibits the same near-tie behavior. Never claim the entire confirmation set is bitwise validated from these checks. Greedy target verification is preserved, but different forward shapes can resolve BF16 ties differently.

## Launch and outputs

`python3 launch.py` prints the prepared DAG without submitting. Full submission additionally requires an explicit `full_authorization.json` receipt locally **and on the staged remote directory**; no receipt is created by the preflight. Full stages refuse to run without it. Once authorized, synchronize this directory's code and receipt, then use `launch.py --launch`.

The14 stages are one shared feature capture; five fits (MSE/AUF/decay and body AUF/decay); eight evaluations (AR, native, unfitted, five fitted rows). AR is measured once, reused for all methods. Four unchanged confirmation workloads each have128 prompts, greedy decoding, cap2,048, single request, warmup excluded. Report arithmetic mean of per-request output tokens/sec, its ratio to native/AR, mean acceptance length, training time and memory separately for each workload/method. Full-fit checkpoints and folded exports are retained. No T4 P2 sweep or full vLLM serving run is launched here.

`collect.py` retrieves small structured evidence/results only. GPU features and model weights remain in the own `spec_decode` tree on node09. Allocation and small-check failures are infrastructure evidence, never scientific experiment results.
