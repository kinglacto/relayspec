# Stock vLLM native DFlash versus AR

Job 34114 completed in 214 seconds on one L40S. Stock vllm serve, no LoRA, no mapper, no custom worker or sitecustomize. Qwen3-4B local target and original native drafter; vLLM 0.28.0+cu129, PyTorch 2.13.0+cu129, Transformers 5.16.1. Default runner/scheduling/compilation; FLASH_ATTN; max_num_batched_tokens=32768; native num_speculative_tokens=15. AR omits speculative_config. Both sequential servers use the same target and five requests, temperature=0, top_p=1, seed=0, thinking disabled, max_tokens=2048.

The authors' server recipe is applied to our Qwen3-4B model pair, not an exact reproduction of the displayed Qwen3.5-27B example or paper hardware. Pinned upstream source, data SHA256 and deviations are in provenance.json. The first five GSM8K test questions use the upstream boxed-answer formatter. return_token_ids is enabled for observation only. Raw request/response records and full logs are retained.

| Prompt | Exact token match | AR tokens | Native tokens | First differing response token (one-based) | AR / native final answer |
|---|---|---:|---:|---:|---|
|1|Yes|247|247|—|18 / 18|
|2|No|174|158|54|3 / 3|
|3|Yes|360|360|—|70000 / 70000|
|4|No|200|198|133|540 / 540|
|5|No|289|291|50|20 / 20|

All five have matching finish reasons and final numerical answers on manual inspection. Three differ in generated text. This demonstrates disagreement in a stock no-adapter setup, not a diagnosis of the exact numerical cause or a population accuracy estimate. Startup and first-request effects make this a correctness diagnostic rather than a publication speed benchmark.
