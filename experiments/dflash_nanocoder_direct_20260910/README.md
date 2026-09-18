# NanoCoder direct-objective study

This family tests teacher-forced causal training as an alternative to DFlash's masked block training. It is **not** an upstream DFlash training recipe. Inference continues to use the audited vLLM DFlash block proposer and exact target verifier, always with the NanoCoder target LoRA active. Whether causal training transfers to that deployment distribution is the question being tested.

For a saved sequence x[0:N], let p be the prompt length. At query t, the frozen drafter receives the clean embedding of x[t], target auxiliary context strictly before t, and draft-stream keys through t. The five target hidden layers are concatenated into h[t] of width 12,800; the fusion emits width 2,560. The drafter's final normalized output z[t] predicts x[t+1]. Supervision covers t=p−1,...,N−2, including the first response token. No response position is sampled or masked.

Let g[t] be the adapted target's final normalized pre-vocabulary-head hidden state at the same prefix and U its unchanged vocabulary head. The tested objectives are:

- CE = −(1/T) Σ_t log softmax(U z[t])[x[t+1]].
- MSE = (1/(T·2560)) Σ_t ||z[t]−g[t]||².
- CE+MSE, with coefficient 1 on each term.

The token mean spans all examples in each global update, not an unweighted mean of per-example losses. All three architectures start at the same previously fitted, BF16-exported NanoCoder fusion F₀:

- Linear residual: F(h)=F₀h+BAh, rank 56, α/r=1.
- Full fusion: F(h)=Wh, W initialized to F₀.
- Nonlinear residual: F(h)=F₀h+B SiLU(Ah), bottleneck 56.

Residual A uses Kaiming uniform initialization; B starts at zero. The new residual adds to an already fitted fusion, so “rank 56” refers to the **new trainable residual**, not the total difference from the native fusion. Linear and nonlinear residuals each train 860,160 parameters; full fusion trains 32,768,000. Every other drafter and target weight remains frozen.

Data: all 18,019 training examples from `HuggingFaceH4/CodeAlpaca_20K`, revision `798c567f69c8f4b12fc191015e59ee34e9afe00d`, actual NanoCoder-target greedy rollouts capped at 16,384 response tokens, stopping normally at EOS. Reuse the 18,016 existing exact rollouts and dense five-layer feature cache; generate the three omitted rows once. Persist the additional final target hidden states for MSE. A cap is not an assertion that every response has that length. The system message is `You are NanoCoder, an expert Senior Full-Stack Engineer and debugging agent.`; use the publisher parquet prompt verbatim as the user message and the pinned adapter chat template with thinking disabled. Evaluation uses the unchanged 128 mapper-held-out NanoCoder prompts and a 2,048-response-token cap.

Optimization: seed 42, three epochs, global batch 8 examples, two GPUs per variant, AdamW (lr 1e−4, betas .9/.999, eps 1e−8, no weight decay), 5% warmup plus cosine decay, gradient norm clip 1, final checkpoint. Keep the final three-example update: 2,253 updates/epoch, 6,759 total. BF16 forwards and FP32 trainable parameters; activation checkpointing and chunked vocabulary projection preserve full sequence supervision. No truncated backpropagation or shortened training prefixes.

The runtime comparison measures request wall time, output tokens/s, speedup against freshly timed native DFlash, accepted draft tokens per verification and acceptance length including the bonus token, plus token/finish-reason agreement against the fixed target AR references. The nonlinear residual remains explicit at runtime, so its extra inference cost is included. The 10% success threshold is speedup >1.10 against native, not against AR. All nine new variants are slower than native; best full_ce is 0.6690×, while prior AUF is 1.0707×. All 1,408 measured outputs match adapted-target AR exactly. See results/table.csv and the final experiment report.

Canonical model and SpecForge pins are recorded in setup/protocol.json and the inherited artifact manifests. Validation JSON records checks of shifted labels, causal masking, final teacher-state/head consistency, gradients, export algebra, longest-sequence memory, batching, and exact deployment outputs before scale. These are audit artifacts, not separate experiment reports.

## Completed execution

All training and evaluation jobs are complete. Evaluation jobs 30699–30702 finished in 25.7–33.2 minutes; CPU finalizer 30703 wrote the report and `results/COMPLETE.json`. Results, raw measurements, validation, and the report are now synced locally. No new deployment is launched because no variant clears the 1.10× threshold. Job IDs remain in `setup/queue_handoff.json`.
