# Learned target-LoRA router with matched sampled-AUF fusion mappers

One BF16 Qwen3-4B target and one frozen DFlash drafter; active GSM8K,KiCad,NanoCoder LoRAs. All mapper checkpoints are reused: fusion-r56,alpha56,4096 unique examples/domain,4096 response-token cap,8 sampled clean-anchor+15-mask blocks,2000 optimizer updates/16000 presentations. AUF loss L=sum(m*w*CE)/sum(m*w),detached strict-prefix correctness weights,first failure included. Native random-A/zero-B initialization,AdamW1e-4,betas(.9,.999),eps1e-8,wd0,clip1,100-step warmup/cosine to2000,seed42,globalbatch8 across2GPUs. Frozen draft body/norms/embed/head. Target feature layers[1,9,17,25,33],dense cache; sampled loss. Checkpoint paths/hashes and measured fitting costs in setup/selection.json. No mapper retraining in this deployment study.

Canonical vLLM AsyncLLM and LoRARequest/Punica kernels with the existing audited request-indexed fusion hook; rank padded to64,alpha/r=1,no bias. Target-ID selects the matching mapper for the entire request. Request batches preserve target/drafter token ordering and original verification. Native and mapped use identical active-target requests. Adapter-specific chat templates,thinking disabled,temperature0,top_p1,top_k disabled,seed0. Actual installed package/source hashes in setup/runtime_*.json. This is custom fusion integration,not an official upstream experiment.

Fixed128 prompts/domain,384 total; existing held-out evaluation data,math/NanoCoder cap2048,KiCad8192. Twelve closed-loop streaming clients; same order in each native/mapped pair. Two repetitions reverse condition order. L40S GPUs,one engine/GPU,max4 assistant GPUs. Exclude model loading/short warmup,retain bounded full-workload JIT warmup separately. Report throughput including workload drain,latency excluding client semaphore wait; include route/render overhead. Every1536 output sequences and finish reasons per policy match selected-target AR references.

Prompt-only hard top1 router:4096 user-only examples/domain,word1/2gram TF-IDF(max32768,min_df2,sublinearTF,L2),multinomial logistic regression C1,lbfgs,max300,tol1e-6,seed42,float64. Fit locally,freeze before timing,verify canonical/export parity and malformed inputs. Router labels are source domain,not quality-optimal experts. Misroutes use AR references for the actually selected target. Router is fixed for each response; no token-level soft target mixing.

| Domain | Mapper training wall min (2 GPUs) |
|---|---:|
| math | 3.83 |
| kicad | 10.51 |
| nanocoder | 4.54 |

Router CPU fitting: 0.944s; held-out source-domain accuracy: 99.740%.

| Repeat | Speedup vs native | Native τ | Mapped τ |
|---|---:|---:|---:|
| 0 | 1.3212x | 5.856 | 7.680 |
| 1 | 1.3243x | 5.856 | 7.680 |

τ=1+accepted draft tokens/verification steps. Full throughput,latency,TTFT,TPOT,memory,acceptance fraction/survival,router probabilities/confusion and per-source latency ratios in results/learned.json. Per-domain ratios are latency under contention; aggregate counters do not establish per-domain acceptance. Existing test sets have been used in prior model selection; these results are exploratory and two repeats do not quantify seed or workload-population uncertainty.

