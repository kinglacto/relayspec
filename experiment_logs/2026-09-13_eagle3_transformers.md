# EAGLE-3 standalone comparison

Status: GSM8K and NanoCoder complete; KiCad and companion EAGLE-AR measurements pending. These are Transformers results on one L40S per request, not vLLM serving results.

The target is Qwen3-4B with the same active domain LoRA used in the DFlash studies, merged through PEFT before inference. The published AngelSlim/Qwen3-4B_eagle3 drafter is reused without adaptation training. No local training was performed; the publisher's drafter training time is unknown, not zero. Model/config hashes and revisions are in `experiments/dflash_ready_20260913/setup/artifacts.json` and `eagle_stage_audit.json`.

Implementation: SafeAILab/EAGLE revision `cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b`; publisher checkpoint revision `fd331e59626c8e95c392381a16ee59d518727fbb`. The documented three-line head-width compatibility patch reads the checkpoint's explicit 128-dimensional attention heads. Upstream tree construction and verification are unchanged. This is a modified upstream integration, not an unmodified official reproduction. The isolated runtime uses Transformers4.53.3, PEFT0.15.2 and the installed PyTorch runtime; runtime install logs are retained on each node.

Evaluation: identical 128 held-out prompt messages/domain; tokenizer chat template with thinking disabled, greedy temperature0/top-p1/top-k0, BF16. Tree configuration: total tokens60, depth7, branching top-k10. Generation caps are 2048 for GSM8K/NanoCoder and8192 for KiCad. Persistent KV capacity covers the largest workload prompt plus the generation cap and tree buffer, including during warmup. Two training prompts with64 generated tokens warm each process. Time is CUDA-synchronized generation including prefill, excluding model load, prompt formatting and warmup. Raw generated token IDs, times and verification counts are saved. Upstream stopping can overshoot the requested cap by a final block; actual output counts are used. Per user instruction, token-agreement and output-length validity checks are not run, so no bitwise-equivalence claim is made.

Primary throughput is the arithmetic mean of each rollout's generated tokens divided by its generation seconds. Acceptance below is total upstream accepted-new-token count divided by total verification steps. The companion EAGLE-AR path is being measured because EAGLE uses its own target KV implementation; an apparent difference from the DFlash driver must not be attributed solely to the drafting algorithm.

| Domain | Prompts | Mean tokens/s | Acceptance | Local fitting time |
|---|---:|---:|---:|---|
| math | 128 | 71.19 | 3.347 | No adaptation fit; pretrained drafter |
| nanocoder | 128 | 81.77 | 3.852 | No adaptation fit; pretrained drafter |
| KiCad | Pending | — | — | No adaptation fit; pretrained drafter |

Reproduction entry point: `experiments/dflash_ready_20260913/eagle_benchmark.py`, configuration `setup/qwen4b.json`. Run with the isolated `.venv-eagle/bin/python`, `--domain math/kicad/nanocoder --method eagle3 --phase full`. Full runs require the preceding bounded domain check. Raw outputs and derived summaries are under `measurements/` and `results/standalone.json`; the two completed rows are not the complete three-domain baseline.
