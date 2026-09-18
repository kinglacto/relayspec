# Longer-output candidate, 2026-09-07
Northwind is no longer recommended for this experiment: user rejected its short outputs.

Candidate: Neobe/en-dhivehi-qwen3-4b-lora-paragraph
Pinned model revision: f9d4119a64caa53c6b89a8566a037befaf015791
Exact base Qwen/Qwen3-4B, LoRA r16 alpha32 seven projections, no DoRA/modules_to_save.
CPU tokenization of the model-card examples using its tokenizer.json: English sentence34 tokens -> published translation260; English paragraph118 -> published translation1017. Text only, excluding instruction/chat wrappers. These are two published samples, NOT a measured average or fresh generations. Longer token length partly reflects Thaana token fragmentation.
Reported gold article-level chrF53.33 on500 human-reference examples, but no same-base score; substantial quality improvement remains unverified. Default usage does not disable thinking; our non-thinking protocol requires a documented deviation and a small quality check.
Dataset Neobe/dhivehi-english-parallel-corpus revision ab4ca1cc41462e922e04f342670c8c90849b2dbd. Public metadata reports457118 sentence pairs,238547 paragraphs,33122 articles. Dataset manually gated, research-only, no redistribution. Anonymous README fetch denied. At least16k independent training paragraphs cannot be verified until access and split/duplicate inspection. Do not silently replace original dataset.
No GPU jobs or model weights downloaded. Suggested next step: obtain dataset access; small matched base/adapter non-thinking quality and generated-length screen before mapper training.

Alternative investigated: prometheus04/qwen3-4b-code-finetuned, revision d2764efc3d65f80b2e6f4c5dd4e996718fe912dc. Exact-base merged LoRA trained on10k rStar-Coder traces. Reported HumanEval62->68.9, MBPP67->58.2; reasoning-trace training and unknown non-thinking output lengths. Not a stronger recommendation given mixed gains.
