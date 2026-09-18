# Rollout length increase study

Same frozen NuminaMath problem split and C-only mapper; 4096-token training continuations, 16384-token output cap on 128 evaluation problems. Compare both training lengths and native8 on paired GPUs. Raw generation, sparse paired features and all timing outputs retained separately from the pilot. Source runtime and verifier are inherited custom vLLM integration, not an official transfer trainer. See config.json and validation records for exact deviations.
