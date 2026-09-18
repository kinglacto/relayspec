# Request metric reconciliation

Read-only audit. Pooled TPS = total generated target tokens / summed end-to-end request seconds. It is not concurrent server throughput. Exact counts compare saved tokens to the local matched AR arm. Recorded step conventions remain separate until initial-token/EOS/cap treatment is matched.

| Study | Domain | Method | N | Pooled TPS | Mean-request TPS | AR exact | Over cap | Recorded step mean |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Ours-LoRA | kicad | ar | 128 | 38.3184 | 38.4212 | 128/128 | 0 | 1 |
| Ours-LoRA | kicad | body_r128 | 128 | 287.3024 | 286.5913 | 10/128 | 0 | 10.49496412242308 |
| Ours-LoRA | kicad | fusion_delta | 128 | 240.6828 | 235.9640 | 10/128 | 0 | 8.777437572293666 |
| Ours-LoRA | kicad | maps_full | 128 | 308.1137 | 309.5617 | 10/128 | 0 | 11.258683888985862 |
| Ours-LoRA | kicad | native | 128 | 164.3630 | 163.3402 | 10/128 | 0 | 5.991175924205833 |
| Ours-LoRA | math | ar | 128 | 38.7876 | 38.8120 | 128/128 | 0 | 1 |
| Ours-LoRA | math | body_r128 | 128 | 163.4591 | 173.4227 | 98/128 | 0 | 5.936735941320293 |
| Ours-LoRA | math | fusion_delta | 128 | 160.3139 | 168.2661 | 98/128 | 0 | 5.808911483253588 |
| Ours-LoRA | math | maps_full | 128 | 164.3052 | 174.9021 | 98/128 | 0 | 5.9916718075262185 |
| Ours-LoRA | math | native | 128 | 125.8430 | 127.1299 | 98/128 | 0 | 4.471685082872928 |
| Ours-LoRA | nanocoder | ar | 128 | 38.9744 | 39.0075 | 128/128 | 0 | 1 |
| Ours-LoRA | nanocoder | body_r128 | 128 | 155.9093 | 164.9562 | 51/128 | 0 | 5.593063117564025 |
| Ours-LoRA | nanocoder | fusion_delta | 128 | 154.0711 | 162.4505 | 51/128 | 0 | 5.541658341658342 |
| Ours-LoRA | nanocoder | maps_full | 128 | 153.2697 | 162.3203 | 51/128 | 0 | 5.549419767907163 |
| Ours-LoRA | nanocoder | native | 128 | 145.5864 | 150.2052 | 51/128 | 0 | 5.110742583379399 |
| Relay-J | Numina128 | ar8 | 128 | 26.0503 | 26.1842 | 128/128 | 0 | — |
| Relay-J | Numina128 | mapped | 128 | 167.8297 | 171.9066 | 128/128 | 0 | 7.0784957807102 |
| Relay-J | Numina128 | native8 | 128 | 163.5698 | 167.6317 | 128/128 | 0 | 7.27410724671397 |
| Relay-K | T3 | native_ar | 128 | 45.7310 | 46.4637 | 128/128 | 0 | 1 |
| Relay-K | T3 | relay_candidate_1 | 128 | 115.4449 | 109.9292 | 128/128 | 0 | 3.8841804399154967 |
| Relay-K | T3 | relay_p | 128 | 114.9327 | 109.6214 | 128/128 | 0 | 3.8909498319432343 |
| Relay-K | T4 | native_ar | 128 | 21.6095 | 21.9820 | 128/128 | 0 | 1 |
| Relay-K | T4 | relay_candidate_1 | 128 | 59.4127 | 58.6880 | 128/128 | 0 | 3.7808224772328174 |
| Relay-K | T4 | relay_p_cross_family | 128 | 51.9727 | 50.7829 | 128/128 | 0 | 3.3054285714285716 |
