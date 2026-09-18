# NanoCoder domain-mixture and drafter-LoRA comparison

Stopped at user request on2026-09-11. All jobs canceled; no queued follow-ups. Completed standalone artifacts retained. Deployment/router follow-up code and artifacts discarded.

Four fresh fits:4000 cached CodeAlpaca examples or4000 publisher-style proxy-mixture examples, crossed with fusion LoRA r56/alpha56 or conventional attention+MLP drafter LoRA r32/alpha64. Trainable counts860160 and9175040; deliberately not parameter-matched. All use three epochs,1500 updates,globalbatch8,twoGPUs,dense AUF,16,384 response cap. The adapted NanoCoder target is active throughout. Cached control rollouts/features are reused.

The exact publisher mixture is unavailable. User approved self-contained task variants:1600 patch/test review prompts,1400 frontend,600 backend,400 code repair/editing prompts. Source TokenBender/code_instructions_122k_alpaca_style at19b59da67914b5fb2e0a5dff937e9917c0cfb7e4. All18016 historical NanoCoder mapper-training prompt hashes and the original128 eval prompts are excluded from the new mixture. Hold out32 prompts per proxy domain. Code repair/editing includes enhancements; agent is a task proxy, not an interactive tool environment. Detailed contract:setup/data_contract.json.

The standalone benchmark evaluates the four new fits, native, and prior18k AUF on both original128 CodeAlpaca and128 proxy-mixture prompts. Greedy nonthinking,2048 eval cap,vLLM/L40S. Training losses,parameters,costs,speedups,acceptance lengths,counters and exact-target agreement are generated into results/ and experiment_logs/2026-09-10_dflash_nanocoder_domain.md at completion. Existing experiment artifacts remain intact. This is one seed and exploratory checkpoint selection, not an independent coding-quality benchmark.

Bounded source/manual, generation-vs-AR, bitwise feature, manual AUF, gradient/chunk, parameter/export and distributed optimizer checks precede the full stages. Future full exports also receive exact-reference inference gates before full evaluation. Machine-readable audits remain in validation/.
