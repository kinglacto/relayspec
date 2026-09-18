# T1 compatibility and objective diagnostics

Completed:32 held-out trajectories, eight prompt-length quantiles per domain; ten existing/interpolated interfaces; eight common response anchors per example. No new fitting. Same saved native-target token sequences throughout.

**What this measures:** source-context relative squared error after frozen RMSNorm; ordinary CE on every valid masked prediction; fraction of positions retained by the AUF first-failure mask; mean consecutive correct proposals before the first failure. Prefix excludes the verifier bonus and is an offline block statistic, not live acceptance. Context averages32 sampled response positions per sequence. This sampling is diagnostic only; MSE training still used50% of prompt and response positions.

| Domain | Interface | Response context error | Ordinary CE | AUF support | Correct prefix |
|---|---|---:|---:|---:|---:|
|math|warm_seen_8192|0.4088|2.1760|56.49%|7.5625|
|math|warm_unseen_8192|0.4084|2.1507|54.47%|7.2188|
|math|warm_unseen_4096|0.3867|2.0634|52.45%|6.9219|
|math|mse|0.1236|1.6939|51.81%|6.7656|
|math|warm_seen_4096|0.3827|2.0695|50.64%|6.6094|
|math|decay_half_mse|0.4928|1.8043|49.79%|6.4844|
|math|auf_half_mse|0.5110|2.1282|48.51%|6.2812|
|math|decay|0.9058|1.9534|47.13%|6.0625|
|math|auf|0.9333|2.6028|45.74%|5.8438|
|math|initial|4.9689|8.6261|6.81%|0.0000|
|gsm|warm_seen_8192|0.3911|1.7586|57.48%|7.5781|
|gsm|auf_half_mse|0.5098|1.9572|55.76%|7.3125|
|gsm|warm_unseen_8192|0.3911|1.7793|55.65%|7.3125|
|gsm|warm_unseen_4096|0.3692|1.8745|55.65%|7.2812|
|gsm|decay_half_mse|0.4933|1.5407|55.01%|7.1875|
|gsm|auf|0.9074|2.0566|54.14%|7.0781|
|gsm|mse|0.1146|1.7817|53.07%|6.8750|
|gsm|warm_seen_4096|0.3686|1.7356|50.91%|6.5625|
|gsm|decay|0.8850|1.6564|50.70%|6.5312|
|gsm|initial|4.6817|9.6898|7.00%|0.0156|
|code|mse|0.2864|2.6039|40.46%|4.8750|
|code|warm_seen_4096|0.4543|3.6100|33.77%|3.8906|
|code|warm_unseen_8192|0.4877|3.5000|32.79%|3.7344|
|code|warm_unseen_4096|0.4510|3.4776|32.24%|3.6719|
|code|warm_seen_8192|0.4818|3.5864|32.02%|3.6250|
|code|auf_half_mse|0.7159|4.1200|28.62%|3.1250|
|code|decay_half_mse|0.6970|3.7045|25.33%|2.6406|
|code|decay|1.2464|4.6468|17.98%|1.5625|
|code|auf|1.2868|5.5081|17.00%|1.4219|
|code|initial|4.6308|9.8854|7.24%|0.0312|
|chat|mse|0.3255|3.8074|28.50%|2.9062|
|chat|warm_seen_4096|0.4547|4.2015|26.99%|2.6719|
|chat|warm_unseen_8192|0.4895|4.1924|26.64%|2.6406|
|chat|warm_seen_8192|0.4873|4.2630|24.65%|2.3594|
|chat|warm_unseen_4096|0.4519|4.2904|24.42%|2.3281|
|chat|auf_half_mse|0.7841|4.9769|22.78%|2.1094|
|chat|decay_half_mse|0.7632|4.5984|21.03%|1.8750|
|chat|decay|1.3749|5.6398|16.36%|1.2188|
|chat|auf|1.4210|6.2094|13.55%|0.8438|
|chat|initial|4.0375|10.7415|7.48%|0.0000|

MSE markedly improves Code/Chat prefix correctness and source-context agreement. GSM8K remains mixed: AUF slightly exceeds MSE prefix correctness despite much higher source reconstruction error. Therefore reconstruction error does not uniquely determine proposal quality, and this does not prove an objective-only causal effect. Cold recipes differ in learning rate and supervision; MSE also receives source-teacher labels.

Warm labels denote three AUF epochs after8k MSE50 epoch3, using seen/unseen4k or8k records. Half-MSE variants average the corresponding cold endpoint matrices and the MSE endpoint without retraining. Their live Math/Code128-prompt measurements are running separately; no speedup is inferred from this table.
