"""Publish stopped-run results from preserved local measurements; no job operations."""
import hashlib,json,re,statistics
from pathlib import Path
R=Path(__file__).resolve().parents[2]; F=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
old=read(R/'experiments/dflash_reconstruction_20260913/results/table.json')
half=read(R/'experiments/dflash_mse50_20260914/results/table.json')
full=read(F/'results/table.json')
lora=[]
for domain in ('math','kicad','nanocoder'):
 o=next(x for x in old if x['domain']==domain)
 auf=o['mean_rollout_tps']/(1+o['speedup_pct_vs_auf']/100)
 for cover,rows in [('50%',half),('100%',full)]:
  x=next(x for x in rows if x['fit']==f'lora_{domain}_mse{cover[:-1]}')
  lora.append(dict(domain=domain,coverage=cover,tps=x['mean_tps'],native=x['mean_tps_speedup_vs_native'],ar=x['mean_tps_speedup_vs_ar'],auf=x['mean_tps']/auf,acceptance=x['acceptance'],seconds=x['fit_seconds'],gpuh=x['fit_gpu_hours']))
(F/'results/lora_coverage.json').write_text(json.dumps(lora,indent=2)+'\n')
header=['| Domain | Coverage | Mean tok/s | × native | Gain/native | Change/AUF | Observed × AR | Acceptance | Fit seconds | Fit GPU h |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
lines=header+[f"| {x['domain']} | {x['coverage']} | {x['tps']:.2f} | {x['native']:.4f} | {100*(x['native']-1):+.2f}% | {100*(x['auf']-1):+.2f}% | {x['ar']:.3f} | {x['acceptance']:.4f} | {x['seconds']:.2f} | {x['gpuh']:.4f} |" for x in lora]
intro='All fits use the same active LoRA target, 4,096 examples, one epoch, 512 updates, LR $10^{-4}$, and 32,768,000 trainable parameters. The 50% and 100% variants cover prompt **and** response positions. Evaluation is 128 prompts/domain with caps 2,048 / 8,192 / 2,048 for GSM8K / KiCad / NanoCoder. Acceptance includes the correction/bonus token. Fitting excludes feature extraction, setup, export and evaluation.'
conclusion='Full coverage leaves acceptance almost unchanged relative to 50%. KiCad retains approximately 20% mean-throughput gain over native DFlash; GSM8K and NanoCoder remain near native performance. These are separate timing passes, so small differences do not establish a reliable coverage benefit. MSE100 and MSE50 produce identical outputs on all 128 prompts per domain (384 total); this is not an AR-equivalence certificate. AR ratios are descriptive timings. Comparisons with AUF also differ in feature backend and supervision structure, and do not isolate the loss alone.'
block='## LoRA MSE coverage results — completed 14 September\n\n'+intro+'\n\n'+'\n'.join(lines)+'\n\n'+conclusion+'\n'
(F/'results/lora_coverage.md').write_text(block)
p=R/'experiment_logs/2026-09-13_dflash_reconstruction.md';text=p.read_text();text=text.replace('## Data, fitting and comparison contract','## Original 32-position data, fitting and comparison contract');text=re.split(r'## (?:Results|LoRA MSE coverage results)',text)[0]+block+'\nSources: [50% measurements](../experiments/dflash_mse50_20260914/results/table.json), [100% measurements](../experiments/dflash_mse100_20260914/results/table.json).\n';p.write_text(text)
p=R/'ablation.md';text=p.read_text();start=text.index('## Additional loss:') if '## Additional loss:' in text else text.index('## LoRA MSE coverage');end=text.index('## Architecture and provenance notes',start);p.write_text(text[:start]+block+'\nExact loss and recipe: [reconstruction report](experiment_logs/2026-09-13_dflash_reconstruction.md).\n\n'+text[end:])
# Paper: preserve sparse control and add both coverage variants explicitly.
p=R/'paper/reconstruction.tex';text=p.read_text();text=text.replace('On its saved response tokens','On its saved token sequences').replace('With frozen fusion blocks $F_i$ and learned native RMSNorm $N$','With frozen fusion blocks $F_i$ and the original RMSNorm $N$ (including its frozen learned gain)')
start=text.index('Average positions');end=text.index('\\begin{table}',start)
text=text[:start]+r'''Average positions within each example, then examples equally. Each domain uses 4,096 saved trajectories capped at 4,096 response tokens. We compare 50\% of prompt and response positions sampled separately, and 100\% of both segments including the final token. Padding is excluded. Sampling is fixed across epochs. Both feature sides use the same token IDs and Transformers BF16 SDPA. All fits use one epoch, global batch eight, 512 updates, two GPUs, AdamW learning rate $10^{-4}$, zero weight decay, 5\% warmup/cosine, clipping one and the final checkpoint. Maps and reconstruction arithmetic use FP32. There is no token loss or draft-body backpropagation. Export folds $F_iW_i$ into the BF16 fusion projection. Every row has 32,768,000 trainable parameters.

'''+text[end:]
start=text.index('\\begin{table}');text=text[:start]+r'''\begin{table}[h]\centering\scriptsize
\begin{tabular}{llrrrrrr}\toprule
Domain & Coverage & Mean TPS & Gain/native & $\tau$ & Fit s & GPU h & AR ratio\\\midrule
'''
for x in lora:
 label={'math':'GSM8K','kicad':'KiCad','nanocoder':'NanoCoder'}[x['domain']];cov=x['coverage'].replace('%',r'\%').replace('32 response positions','32 resp.')
 text+=f"{label} & {cov} & {x['tps']:.2f} & ${100*(x['native']-1):+.2f}$\\% & {x['acceptance']:.4f} & {x['seconds']:.2f} & {x['gpuh']:.4f} & {x['ar']:.3f}\\\\\n"
text+=r'''\bottomrule\end{tabular}
\caption{LoRA-target five-W reconstruction with half and complete token coverage. Each row evaluates the same 128 prompts/domain. TPS is the mean of request rates; $\tau$ includes the correction/bonus token. Fit costs exclude paired prefill, setup, export and evaluation. AR ratios are descriptive timing ratios, not certified identical-output speedups.}
\end{table}
The evaluation caps are 2,048/8,192/2,048 for GSM8K/KiCad/NanoCoder. Complete versus half coverage gives essentially unchanged acceptance. All 128 output sequences per domain agree between these two variants; this does not certify AR equivalence. Separate timing passes do not establish the significance of small throughput changes. At complete coverage the throughput changes relative to the existing AUF checkpoints are '''+', '.join(f'${100*(x["auf"]-1):.2f}$\\%' for x in lora if x['coverage']=='100%')+r''', respectively. AUF used vLLM features and block-token supervision, whereas reconstruction uses Transformers paired features. Therefore the comparison remains a practical recipe comparison rather than an isolated loss-only experiment.
'''
p.write_text(text)
p=R/'paper/main.tex';text=p.read_text();start=text.index('\\paragraph{Feature reconstruction') if '\\paragraph{Feature reconstruction' in text else text.index('\\paragraph{Dense reconstruction');end=text.index('\n\n',start);text=text[:start]+r'''\paragraph{Dense reconstruction preserves the coverage study's conclusion.}
We fit five-W using normalized intermediate-feature and post-RMSNorm context reconstruction on 4,096 examples for one epoch. With every prompt and response token supervised, mean throughput changes versus native DFlash are $-1.83$\%, $+20.50$\%, and $-1.37$\% for GSM8K, KiCad, and NanoCoder. Fitting takes 34.12, 381.61, and 37.45 seconds on two GPUs, excluding paired feature extraction and setup. Acceptance is nearly unchanged from 50\% coverage: 4.4696 versus 4.4665, 7.2064 versus 7.2083, and 4.9742 versus 4.9573. Thus denser reconstruction does not close the gap to the tested AUF recipe; feature backend and supervision structure remain confounds. Appendix~\ref{app:reconstruction} retains all six coverage/domain results, the exact objective and timing limitations.'''+text[end:];p.write_text(text)
(R/'paper/data/sweep/reconstruction_coverage.json').write_text(json.dumps(lora,indent=2)+'\n')
print('Published six LoRA coverage rows to reports and paper sources')
