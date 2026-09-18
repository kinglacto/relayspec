# Qwen3-4B application LoRA selection — 2026-09-07

Scope: original `Qwen/Qwen3-4B`, ordinary released LoRA, short inputs, direct output without thinking, public training data, and evidence of useful task improvement. No GPU experiments or weight downloads were performed. Metrics below are author-reported; inspecting their files is not independently reproducing inference.

## Recommended first diagnostic: Northwind support

Adapter: https://huggingface.co/sanidhya1910/northwind-support-lora

Complete source, data, raw predictions: https://huggingface.co/spaces/sanidhya1910/northwind-support-lora/tree/main

Actual adapter config names Qwen/Qwen3-4B, standard rank-16 LoRA, alpha 32, seven attention/MLP projections, no modules_to_save, no DoRA. Model revision bde2ca0bf155c9b394ae214a3d5d98fd1cd5169c. Some README commands retain an older blackburn1910 namespace; use the verified current repository.

On 200 held-out synthetic conversations, greedy, non-thinking:

| Metric | Base + full policy | Base + policy + two examples | Adapted + short prompt |
|---|---:|---:|---:|
| Intent accuracy | 64.0% | 70.5% | 98.5% |
| Next-action accuracy | 49.0% | 55.0% | 88.5% |
| Priority accuracy | 63.0% | 62.5% | 95.0% |
| Policy set exact match | 38.0% | 50.5% | 88.5% |
| Mean input tokens | 1078.7 | 1394.7 | 98.7 |
| Mean output tokens | 99.0 | 106.2 | 91.2 |

Read the actual metrics JSON and evaluator. Evaluation predicts the final assistant turn, includes reference previous turns for multi-turn cases, and measures structured ticket fields rather than prose correctness. Training: 1400 conversations, 1938 assistant turns. Public data train/test/validation files and generator are present in the Space.

Useful application hypothesis: company-specific policy adapters served with one shared drafter and small per-adapter mappers. This is a hypothesis, not demonstrated by a single adapter. The model already uses a short deployment prompt, addressing the user's SQL context objection.

Limitations: fictional retailer; test wording comes from the same template generator; 48% of normalized prose repeats training answers. Neither real-world generalization nor response quality is established. Comparison against a base lacking all policy information is inappropriate as the headline; compare to the full-policy/few-shot base. Prompt compression is not mapper speedup. Our speed comparison must keep the adapted target, prompt, runtime and outputs identical across AR/native draft/mapped draft.

## Alternative: constrained English–Spanish subtitle translation

Adapter: https://huggingface.co/Hookem22/qwen3-4b-subtitle-es-v4adv-lora

Dataset: https://huggingface.co/datasets/Hookem22/subtitle-es-v4adv

Dataset card reports scene-level constraint adherence 5.6% base versus 47.2% adapted (+41.6 percentage points), only 36 held-out scenes. Inputs 8–28 subtitle lines; outputs must preserve line count and stay within 42 characters per line. Training data publicly available: 1577 scenes, 27551 line pairs. Direct non-thinking task.

Adapter config refers to original-Qwen3-4B Unsloth 4-bit derivative; v3's detailed card explicitly documents evaluation on unquantized Qwen/Qwen3-4B. Do not infer identical v4 evaluation details from v3 without checking its upstream run artifacts. v4 model card is mostly boilerplate. Weights exist at revision 3b0b976a76472013b9bc99bbae52d11e1c221776.

Limitations: tiny evaluation, most scenes still fail, constraint adherence is not translation fidelity. The dataset references a project harness without providing its repository URL. This is less ready for faithful reproduction than Northwind.

## Research alternative: XQDT factual-alignment verifier

Adapter: https://huggingface.co/Loria-MosAIk/xqdt-webnlg-qwen3-4b

Paper: https://arxiv.org/html/2608.29948v1

Code: https://github.com/guihuzhang/xqdt

Exact Qwen3-4B LoRA with training manifest and published code/data artifacts. Identifies omitted, unsupported and incorrect facts between a passage and structured triples; returns localized error tables. The paper reports 90.4 macro triple-level F1 on synthetic WebNLG versus 59.3 for prompted GPT-5.1. That is NOT a same-Qwen3-4B base-to-adapter gain. An identical-base baseline remains needed. Synthetic-label audit finds additional unlabelled errors, explicitly documented in the paper. No demonstrated non-thinking/runtime reproduction here. Output length and decode fraction need measuring.

## Other candidates investigated and rejected

- ChineseErrorCorrector3: useful established exact-base task, but full fine-tuning rather than a released ordinary 4B LoRA.
- German teacher: compares mainly to another fine-tuned model; does not establish same-base quality gain.
- 5G root-cause adapter: 99.1% system result combines preprocessing changes, voting and some base thinking-mode routing. Do not attribute the reported ~12→99% change to LoRA alone.
- FailureSensorIQ: released adapter trained on all labelled validation rows; cross-validation overlaps underlying asset/anchor pairs, and generation is essentially answer selection.
- Dhivehi translation: public adapters but training corpus gated and no published base score in the inspected cards.
- RustMentor and SKiDL: exact model lineage, but no convincing same-base task gain.
- SQL-R1: different Base checkpoint and context shape rejected by user.

## Minimal next experiment if selected

Use Northwind's upstream data, prompt, parser and rule labels, pinned using sources.json. Audit representative single/multi-turn, escalation, malformed and equivalent-format cases before scaling. Reproduce quality on the existing 200 examples, then use a fixed 128-prompt latency panel. Maintain the current maximum four assistant GPUs and vLLM runtime. No LoRA or mapper sweep before checking stock drafter acceptance on this adapted target.

Report pooled acceptance length (1 + accepted draft tokens / verification steps), exact token agreement, request latency and speedup multipliers. Measure prefill/decode fractions; hypothetical Amdahl examples are not measured benefits. A 2x decode gain gives 1.67x total at 80% decode share or 1.11x at 20%, before additional overhead.
