Latest Phase 2 results: [complete consolidated report](../phase2_results.md).
Updated LoRA MSE coverage: [50% / 100%](2026-09-13_dflash_reconstruction.md).

For the current end-to-end project state, recipes, completed/pending work, and
scratch dependencies, begin with [context.md](../context.md). E2 and the
T1/T2/T4 same-domain extensions are complete. E2c and the full E3--E5
scientific stages are not launched.

# Experiment reports

Each report records the final valid experiment, methods, metrics and limitations. Validation and operational evidence remain in the backing artifact directories.

| Study | Report |
|---|---|
| E2 expansion: training-subset repeats and sampled evaluation | [2026-09-21_expansion_e2](2026-09-21_expansion_e2.md); [all results](../expansion_results.md) |
| Same-domain CodeAlpaca/Chat cross-transfer robustness | [2026-09-23_dflash_matched_domain_robustness](2026-09-23_dflash_matched_domain_robustness.md) |
| T2/T4 same-domain CodeAlpaca/Chat cross-transfer controls | [2026-09-24_dflash_matched_domain_t2_t4](2026-09-24_dflash_matched_domain_t2_t4.md) |
| GSM8K LoRA: token-trained interface versus drafter LoRA | [2026-09-07_dflash_lora_objective](2026-09-07_dflash_lora_objective.md) |
| GSM8K LoRA: feature-reconstruction mapper | [2026-09-07_dflash_lora_pilot](2026-09-07_dflash_lora_pilot.md) |
| LoRA drafter rank and compression study — 2026-09-07 | [2026-09-07_dflash_lora_rank](2026-09-07_dflash_lora_rank.md) |
| Constant and context-dependent components of math fusion adaptation | [2026-09-08_dflash_fusion_mechanism](2026-09-08_dflash_fusion_mechanism.md) |
| Fusion updates versus five factorized replacement maps | [2026-09-08_dflash_interface_architecture](2026-09-08_dflash_interface_architecture.md) |
| KiCad-LoRA target: original versus adapted DFlash drafter | [2026-09-08_dflash_kicad_mapping](2026-09-08_dflash_kicad_mapping.md) |
| Matched training-target and direct-rank controls | [2026-09-08_dflash_lora_decisive_controls](2026-09-08_dflash_lora_decisive_controls.md) |
| DFlash interface adaptation across math and subtitle workloads | [2026-09-08_dflash_workload_transfer](2026-09-08_dflash_workload_transfer.md) |
| Rust coding-LoRA: adaptation location and capacity | [2026-09-09_dflash_coding_architectures](2026-09-09_dflash_coding_architectures.md) |
| Why Rust and CS benefit less from fusion adaptation | [2026-09-09_dflash_coding_diagnosis](2026-09-09_dflash_coding_diagnosis.md) |
| Coding-LoRA target: Rust interface adaptation | [2026-09-09_dflash_coding_lora](2026-09-09_dflash_coding_lora.md) |
| Computer-science INT4 target: standalone DFlash adaptation | [2026-09-09_dflash_cs_awq](2026-09-09_dflash_cs_awq.md) |
| Math + KiCad + CS: fusion MoE with two resident target engines | [2026-09-09_dflash_cs_moe](2026-09-09_dflash_cs_moe.md) |
| What the fusion LoRA learns across four targets | [2026-09-09_dflash_fusion_interpretability](2026-09-09_dflash_fusion_interpretability.md) |
| Shared fusion-expert deployment across target LoRAs | [2026-09-09_dflash_moe_deployment](2026-09-09_dflash_moe_deployment.md) |
| Concurrent multi-LoRA serving with request-selected draft fusion adapters | [2026-09-09_dflash_multilora_serving](2026-09-09_dflash_multilora_serving.md) |
| NanoCoder: fusion-only adaptation | [2026-09-09_dflash_nanocoder](2026-09-09_dflash_nanocoder.md) |
| NanoCoder: dense token supervision for fusion LoRA | [2026-09-09_dflash_nanocoder_dense](2026-09-09_dflash_nanocoder_dense.md) |
| NanoCoder: where fusion adaptation helps and fails | [2026-09-09_dflash_nanocoder_diagnosis](2026-09-09_dflash_nanocoder_diagnosis.md) |
| NanoCoder acceptance-aware objective comparison | [2026-09-09_dflash_nanocoder_objectives](2026-09-09_dflash_nanocoder_objectives.md) |
| NanoCoder: continued fusion training with more examples and longer rollouts | [2026-09-09_dflash_nanocoder_scaling](2026-09-09_dflash_nanocoder_scaling.md) |
| Multi-LoRA serving under varied traffic composition | [2026-09-09_dflash_serving_traffic](2026-09-09_dflash_serving_traffic.md) |
| Learned context steering versus fusion adaptation | [2026-09-09_dflash_steering](2026-09-09_dflash_steering.md) |
| Causal analysis of learned context steering | [2026-09-09_dflash_steering_causality](2026-09-09_dflash_steering_causality.md) |
| DFlash cross-size drafter transfer | [dflash_cross_size](dflash_cross_size.md) |
| Learned target-LoRA selection with matched DFlash adaptation | [2026-09-10_dflash_target_router](2026-09-10_dflash_target_router.md) |

| NanoCoder: dense causal CE and hidden-state regression | [2026-09-10_dflash_nanocoder_direct](2026-09-10_dflash_nanocoder_direct.md) |

| GSM8K/KiCad AUF versus uniform fusion loss | [2026-09-10_dflash_auf_domains](2026-09-10_dflash_auf_domains.md) |

| AUF training duration on 4,096 unique examples (GSM8K/KiCad) | [2026-09-10_dflash_auf_scale](2026-09-10_dflash_auf_scale.md) |

Acceptance length τ includes the verifier token. Standalone speed uses summed request timing; explicitly concurrent serving studies use workload makespan. Token equality establishes inference agreement on the tested inputs, not target task accuracy.

- [AUF prefix with exponential tail](2026-09-11_dflash_auf_tail_decay.md): queued GSM8K/KiCad/NanoCoder fusion-loss comparison; no results yet.
