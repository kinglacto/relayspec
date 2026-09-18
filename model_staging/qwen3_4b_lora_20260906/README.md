# Qwen3-4B LoRA candidates — local acquisition and node12 mirror

Downloaded first to this local folder at the user's explicit request. The same folder is mirrored under `/tmp/yashas.kotre/spec_decode/model_staging/qwen3_4b_lora_20260906/`. No target model was downloaded and no GPU experiment was launched.

All three adapter configs declare `Qwen/Qwen3-4B`, the model family used in our completed DFlash experiments. They do not pin the exact base-model training commit. Our target pin is `1cfa9a7208912126459214e8b04321603b3df60c`; matching this exact training commit is therefore unverified. Each adapter repository is separately pinned in manifest.json, with file hashes and tensor validation.

| Folder | Source | Intended task | Candidate limitations |
|---|---|---|---|
| translation | https://huggingface.co/Neobe/dhivehi-en-qwen3-4b-lora-paragraph | Dhivehi→English paragraph translation | Author reports translation scores; not reproduced. Source parallel corpus is gated. Author recipe includes repetition controls and a particular prompt; preserve these for later protocol design. |
| creative_writing | https://huggingface.co/TanXS/Qwen3-4B-LoRA-ZH-WebNovelty-v0.0 | Chinese fiction from scene/type instructions | No independently verified quality gain; preserve author's plain prompt/completion contract. |
| function_calling | https://huggingface.co/minpeter/LoRA-Qwen3-4b-v1-iteration-02-sf-apigen-02 | API/function calling | Diagnostic candidate, not an endorsed improvement: card reports severe parallel-call regressions. Training config lists both train.jsonl and test.jsonl as training inputs; neither should be treated as held-out. QLoRA training and ChatML template differ from our BF16/nonthinking benchmark defaults. |

All cards declare Apache-2.0. Original cards/configs/tokenizer artifacts are retained unchanged. Do not execute downloaded code. Only safetensors adapter weights are acquired; training_args.bin/optimizer/checkpoints are excluded. Metadata/tensor checks confirm expected projection dimensions, complete A/B pairs, finite tensors and nonzero B updates. No embeddings/head updates are present. When a tokenizer is supplied, compare its tokenizer model and added token IDs against the staged base.

These are structurally checked candidates. This acquisition does not establish vLLM runtime compatibility, nonthinking behavior, downstream task quality, or speculative acceptance. Those require a separately specified small validation before any large run. Do not silently replace author's prompting or interpret model-card scores as our measurements. Excluded similarly named adapters built on Qwen3-4B-Base, Qwen3-4B-Instruct-2507, Qwen3-4B-Thinking-2507 or Qwen3-Embedding-4B.

`download.py` performs pinned retrieval and static validation; `manifest.json` records upstream file sizes/SHA256 and revisions; per-folder `validation.json` records tensor shapes and tokenizer checks; `transfer_receipt.json` records verified remote checksums. Local files remain available in the IDE.
