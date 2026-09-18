import json,math,hashlib,statistics
from pathlib import Path
R=Path(__file__).resolve().parents[1]; sources={}
def read(p):
 p=R/p; sources[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())
def load(p,method=None):
 d=read(p);assert d.get('complete',True),p
 r=d.get('rows')
 if r is None:r=d['methods'][method or 'probe']
 assert len(r)==128,(str(p),len(r));assert len({x.get('id',x.get('group_id')) for x in r})==128
 return r
def metrics(r):
 t=sum(x['seconds'] for x in r);n=sum(len(x['output_ids']) for x in r);a=v=0
 for x in r:
  lengths=x.get('emitted_lengths',x.get('acceptance_lengths'))
  if lengths is not None:a+=sum(lengths);v+=len(lengths)
  else:a+=x.get('accepted_total',x.get('accepted_new_tokens_upstream',x.get('accepted_tokens_upstream',0)));v+=x.get('verification_steps',0)
 return dict(tps=statistics.mean(len(x['output_ids'])/x['seconds'] for x in r),pooled=n/t,seconds=t,tokens=n,accept=a/v if v else None,steps=v,accepted=a,mean=t/len(r),p50=statistics.median(x['seconds'] for x in r),p95=sorted(x['seconds'] for x in r)[math.ceil(.95*len(r))-1])
def table(h,rows):return '\n'.join(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'
def f(x,n=2):return '—' if x is None else f'{x:.{n}f}'
def fit(p):
 if not (R/p).exists():return None
 return read(p)
metricnote='''## Metric definitions

All result rows contain 128 requests. Mean TPS is the arithmetic mean of each request's returned-token count divided by its full request latency. Pooled TPS is total returned tokens divided by summed request latency. Native-relative speedup is the ratio of mean TPS within the same drafter family. Latency saving is $100(1-T/T_{native})$ on the cohort; it need not equal $100(1-1/S)$ for a mean-TPS speedup $S$. Positive changes mean improvement. Acceptance length is pooled emitted verification tokens divided by verification steps, including correction/bonus tokens; DFlash excludes its initial prefill token. EAGLE uses its saved upstream emitted-token counters. These are not percentages of proposed tokens accepted. EAGLE and DFlash use different proposal structures, so equal acceptance lengths do not imply equal cost. Timings are single passes, not statistical proof of small differences. Fit time excludes feature extraction and model setup.
'''
arch='''For layer slot $i$, the MLP is

$$
g_i(h)=W_i h+B_i\\operatorname{SiLU}(A_i h),\\qquad z=\\sum_i F_i g_i(h_i),\\qquad c=N(z).
$$

$F_i$ is the original frozen fusion block, and $N$ is the original frozen RMSNorm. $A_i$ reduces to 256 coordinates; $B_i$ expands back to the source width. The draft body, target, source embedding/head, fusion and normalization remain frozen. $B_i$ starts at zero. At deployment $F_iW_i$ and $F_iB_i$ are precomputed; the nonlinear branch remains active. EAGLE instead uses three **linear** maps $g_i(h)=W_i h$, folded completely into its original fusion. It has no MLP branch.
'''
loss='''For reconstruction, define $D(u,v)=\\lVert u-v\\rVert_2^2/(\\lVert v\\rVert_2^2+10^{-6})$. With $K$ maps and selected token positions $S_b$ in example $b$:

$$
L_{MSE}=\\frac1B\\sum_b\\frac1{|S_b|}\\sum_{p\\in S_b}\\left[\\frac1K\\sum_{i=1}^K D(g_i(h^t_{bpi}),h^s_{bpi})+D\\left(N\\left(\\sum_iF_i g_i(h^t_{bpi})\\right),N\\left(\\sum_iF_i h^s_{bpi}\\right)\\right)\\right].
$$

The target and source process the **same saved tokens**. Selected positions retain their full causal context; sampling removes supervised positions, not preceding context.
'''
allmetrics={};docs={};tabs={}
for phase in [1,2]:
 p1=phase==1;domains=['math','kicad','nanocoder'] if p1 else ['math','gsm','code','chat'];labels={'math':'GSM8K' if p1 else 'Math','kicad':'KiCad','nanocoder':'NanoCoder','gsm':'GSM8K','code':'Code','chat':'Chat'}
 text=f'# Phase {phase} — new MLP and EAGLE mapper results\n\nSnapshot: 16 September 2026. Only complete 128-request cohorts are included. '+('All six new evaluations are complete.\n\n' if p1 else 'All eight new evaluations are complete.\n\n')+arch
 if p1:
  text+='''## Training recipe

The target is **Qwen3-4B with the corresponding existing GSM8K, KiCad or NanoCoder LoRA active**, both in training trajectories and evaluation. Source features for EAGLE reconstruction come from base Qwen3-4B. All maps are square, 2,560 to 2,560; $W_i$ starts at identity, $A_i$ at Xavier and $B_i=0$.

| Setting | DFlash MLP and old 5W AUF | EAGLE three linear maps |
| --- | --- | --- |
| Data | Same 4,096 saved domain-specific trajectories, response cap 4,096 | Same saved token sequences; new paired EAGLE features |
| Trainable parameters | MLP 39,321,600; old 5W 32,768,000 | 19,660,800 |
| Loss | AUF, first greedy error included; 32 response anchors/example | Normalized layer + post-RMSNorm context MSE |
| Coverage | Up to 15 supervised positions per block; AUF masks positions after first error | Every prompt and response position (100%) |
| Schedule | One epoch, 512 optimizer updates, final checkpoint | Same |
| Optimizer | AdamW, LR 0.0001, weight decay 0, clip norm 1; 5% warmup then cosine | Same |
| Batch | Two GPUs, two examples/GPU, two accumulation steps: global batch 8 | Same |
| Precision/seed | FP32 trainable maps; frozen BF16 model; seed 42 | FP32 maps/loss, BF16 cached features/export; seed 42 |

AUF uses the unchanged parent block construction: one clean anchor plus 15 masked positions, bidirectional within-block attention and only prior target context. For valid position $j$, the detached weight is one if every earlier proposal was correct; the first wrong token is included. With CE $\\ell_j=-\\log q_j(x_j)$, the local loss is $\\sum_j w_j\\ell_j/\\sum_j w_j$, masking invalid positions. The optimizer averages the four locally normalized microbatch losses from two GPUs and two accumulation steps. There is no positional decay in this pilot. EAGLE MSE is a different objective and feature workload: the comparison is not an isolated architecture ablation.

'''+loss+'''## Evaluation recipe

One L40S GPU/request stream; Transformers BF16, greedy nonthinking, temperature 0, top-p 1, top-k 0. The same 128 saved domain prompts and original chat templates/tokenizers are used. Response cap is 2,048 for GSM8K/NanoCoder and 8,192 for KiCad. Two 64-token warmups are excluded; CUDA synchronization brackets the complete generation call. The LoRA is merged into the frozen target. DFlash uses block size 16; EAGLE uses its existing tree (60 tokens, depth 7, top-k 10). DFlash keeps its canonical stopping contract; EAGLE retains the upstream raw output tail, including possible cap overshoot, matching its saved Phase1 control. KiCad EAGLE evaluation uses eight disjoint 16-prompt shards across eight L40S GPUs (four on each of node07 and node09); each GPU processes requests serially, with two excluded warmups per shard. Summed request latency is not the eight-GPU job wall time. Old 5W results below are the Transformers evaluations of the original AUF32 checkpoints, not their vLLM results.

'''
 else:
  text+='''## Training recipe

Target Qwen3-8B; source drafter originally trained for Qwen3-4B. Map width is **4,096 to 2,560**. MLP uses five maps; EAGLE uses three taps (HF hidden-state indices 2, 18, 33). All $W_i$ and MLP $A_i$ start at Xavier; $B_i=0$. These are trained from scratch, not refinements of the old mapper.

| Setting | New MLP / EAGLE and selected old 5W MSE |
| --- | --- |
| Training data | 16,384 existing T1 NuminaMath trajectories; saved response cap 4,096 |
| MSE positions | Deterministic 25% of prompt and response tokens separately, nested in the saved 50% sample; fixed across epochs |
| Objective | Normalized per-layer MSE plus post-frozen-RMSNorm context MSE |
| Schedule | Three epochs, 6,144 updates, final checkpoint |
| Optimizer | AdamW, LR 0.001, weight decay 0, clip norm 1; 5% warmup then cosine |
| Batch | Two GPUs × two examples × two accumulation steps = global batch 8 |
| Precision | FP32 trainable maps/loss, TF32 disabled, BF16 cached features/export; seed 42 |
| Parameters | 5W 52,428,800; MLP 60,948,480; EAGLE 31,457,280 |

The old AUF comparator is explicitly **8,192 examples, three epochs, LR 0.0001, 32 response anchors/example**, five Xavier linear maps. Its AUF loss supervises the correct prefix and first greedy error in each block. It is included to show the earlier token-loss recipe; unlike the selected 5W MSE control it is not a matched-data, matched-loss MLP ablation.

'''+loss+'''## Evaluation recipe

Transformers, one L40S, BF16, greedy nonthinking (temperature 0, top-p 1, top-k 0), 128 original prompts each from Math, GSM8K, Code and Chat; response cap 2,048. Two 64-token warmups are excluded. CUDA synchronization brackets each complete generation call. DFlash uses block size 16; EAGLE uses the pinned tree settings (60 tokens, depth 7, top-k 10). The EAGLE raw tail is preserved in artifacts but returned output is truncated by the existing T1 response-prefix contract; throughput uses returned tokens, while acceptance uses upstream emitted counters. Native and AR controls are reused; no baselines were rerun. MLP and selected 5W use the same training recipe and heldout cohorts.

'''
 text=text.replace('\n## ', '\n\n## ');text+=metricnote;perf=[];counts=[];changes=[];costs=[];arrows=[];phase_metrics={}
 for dom in domains:
  label=labels[dom];records={};fits={}
  if p1:
   base=Path('experiments/dflash_ready_20260913/measurements')
   for key,suffix in [('DFlash native','1_native'),('5W AUF','0_full')]:records[key]=load(base/f'{dom}_bfloat16_full_{dom}_{suffix}_part0.json')
   records['EAGLE native']=load(base/f'qwen4b_{dom}_eagle3_full_part0.json')
   fits['5W AUF']=fit(Path(f'experiments/dflash_auf32_20260912/modules/{dom}_maps_full/maps_full/summary.json'))
   for key,kind in [('MLP AUF','mlp'),('EAGLE MSE','eagle')]:
    path=Path(f'experiments/phase1_extensions_20260916/measurements/{dom}_{kind}.json')
    if (R/path).exists() and read(path).get('complete'):records[key]=load(path)
    fits[key]=fit(Path(f'experiments/phase1_extensions_20260916/{kind}/modules/{dom}/'+('maps_full/' if kind=='mlp' else '')+'summary.json'))
  else:
   base=Path('experiments/dflash_phase2_20260913')
   records['DFlash native']=load(base/f'measurements/T1_native_{dom}_part0.json');records['EAGLE native']=load(base/f't1_eagle/measurements/{dom}.json')
   records['5W MSE25']=load(Path(f'experiments/dflash_phase2_final_20260915/artifacts/T1/selected_standalone/T1_mse25_n16384_e3_lr0.001_{dom}_part0.json'))
   records['5W AUF (8k)']=load(base/f'measurements/T1_sweep_auf_n8192_a32_e3_{dom}_part0.json')
   for key,kind in [('MLP MSE25','mlp'),('EAGLE MSE25','eagle')]:
    records[key]=load(Path(f'experiments/dflash_extensions_20260916/measurements/{kind}_{dom}.json'));fits[key]=fit(Path(f'experiments/dflash_extensions_20260916/runs/{kind}_n16384/summary.json'))
   fits['5W AUF (8k)']=fit(base/'results/node09/runs/T1_sweep_auf_n8192_a32_e3/summary.json')
  ids=lambda r:{x.get('id',x.get('group_id')) for x in r}
  assert all(ids(v)==ids(next(iter(records.values()))) for v in records.values()),dom
  ms={k:metrics(v) for k,v in records.items()};phase_metrics[dom]=ms
  if p1:
   arr=[]
   for ap in sorted((R/'experiments/dflash_transformers_20260912/measurements').glob(f'{dom}_bfloat16_full_rerun_baselines_part*.json')):arr+=read(ap.relative_to(R))['methods']['ar']
   assert len(arr)==128 and ids(arr)==ids(records['DFlash native'])
   ar=metrics(arr);ear=metrics(load(base/f'qwen4b_{dom}_eagle_ar_full_part0.json'))
  else:
   ar=metrics(load(base/f'measurements/T1_ar_{dom}_part0.json'));ear=None
  for key,m in ms.items():
   reference=ear if key.startswith('EAGLE') else ar
   if reference:arrows.append([label,key,f(reference['tps']),f(m['tps']),f(m['tps']/reference['tps'],4)+'×'])

  for key,m in sorted(ms.items(),key=lambda kv:(kv[0].startswith('EAGLE'),-kv[1]['tps'])):
   native=ms['EAGLE native' if key.startswith('EAGLE') else 'DFlash native'];m['native_ratio']=m['tps']/native['tps'];m['latency_saving']=100*(1-m['seconds']/native['seconds'])
   perf.append([label,key,f(m['tps']),f(m['pooled']),f(m['native_ratio'],4)+'×',f(m['accept'],3),f(m['seconds']),f(m['latency_saving'])+'%'])
   counts.append([label,key,m['tokens'],m['steps'],m['accepted'],f(m['mean']),f(m['p50']),f(m['p95'])])
  for key in [k for k in ms if k.startswith('MLP') or k.startswith('EAGLE MSE')]:
   for baseline in (['5W AUF'] if p1 else ['5W MSE25','5W AUF (8k)'])+(['EAGLE native'] if key.startswith('EAGLE') else []):
    a,b=ms[baseline],ms[key];changes.append([label,key,baseline,f(a['tps']),f(b['tps']),f(100*(b['tps']/a['tps']-1))+'%',f(a['accept'],3),f(b['accept'],3),f(b['accept']-a['accept'],3),f(100*(1-b['seconds']/a['seconds']))+'%'])
  for key,s in fits.items():
   if s is None:continue
   hist=s.get('history',[]);last=hist[-1] if hist else {};lossval=last.get('mean_batch_loss',last.get('loss'))
   if p1 or dom=='math':costs.append([label if p1 else 'All four',key,s.get('trainable_parameters','—'),f(s['training_seconds']/60,3),f(s.get('training_gpu_hours',s['training_seconds']*2/3600),4),f(lossval,6)])
 if not p1:costs.insert(0,['All four','5W MSE25',52428800,'24.9','0.8300','See original fit record'])
 headers=['Dataset','Method','Mean TPS','Pooled TPS','vs family native','Acceptance length','Total latency (s)','Latency saving vs native']
 ch=['Dataset','New method','Reference','Old TPS','New TPS','TPS change','Old length','New length','Length change','Latency saving vs reference']
 co=['Dataset','Method','Returned tokens','Verification steps','Emitted counter','Mean latency (s)','Median (s)','P95 (s)']
 ct=['Dataset','Method','Trainable parameters','Fit minutes','Fit GPU-hours','Last logged loss']
 text+='\n## Results: grouped by dataset and drafter family, descending throughput\n\n'+table(headers,perf)
 text+='\n## Explicit old 5W comparison\n\nThe EAGLE-to-5W rows compare complete pipelines, not matched drafter architectures. Acceptance counters also follow their respective upstream conventions.\n\n'+table(ch,changes)
 text+='\n## Saved AR comparison\n\n'+table(['Dataset','Method','AR mean TPS','Method mean TPS','vs AR'],arrows)+'\nAR records use the matching saved target and evaluation backend. No new AR runs were launched. Phase2 EAGLE has no separately saved EAGLE-runtime AR control in this extension table, so no such ratio is inferred.\n'
 text+='\n## Token counts and request latency\n\n'+table(co,counts)
 text+='\n## Fitting cost\n\n'+table(ct,costs)+'\nLast logged MSE loss is a sampled final-batch diagnostic; AUF summaries report mean microbatch loss over the epoch. These values are not directly comparable across objectives or datasets. GPU-hours here count the fitting loop only, not allocation time.\n'
 if p1:
  ext=[]
  for dom in domains:
   p=Path(f'experiments/phase1_extensions_20260916/eagle/paired/{dom}/worker_0.json')
   if (R/p).exists():
    s=read(p);ext.append([labels[dom],s['examples'],f(s['prefill_seconds_this_attempt']/60),f(s['wall_seconds_this_attempt']/60)])
  text+='\nEAGLE requires fresh paired feature extraction; DFlash reuses its existing feature cache. Completed capture receipts report:\n\n'+table(['Dataset','Examples','Teacher passes (min)','Capture wall time (min)'],ext)

  text+='\n## Interpretation\n\nMLP versus old 5W AUF is the direct architecture comparison: same data, AUF32 loss and fitting schedule. The three-map EAGLE fit tests feature reconstruction for an active LoRA target; it does not test AUF-trained EAGLE. Its fitting loop omits draft-body/vocabulary-head backpropagation, explaining why fit-only time is much smaller; feature capture must still be counted. Small throughput differences without acceptance gains should not be called a robust architectural improvement.\n'
 else:text+='\n## Interpretation\n\nThe matched comparison is MLP MSE25 versus 5W MSE25. Small or workload-dependent acceptance changes do not establish an advantage for the nonlinear interface, and its residual branches add inference work. The EAGLE transfer must be assessed against native EAGLE as well as DFlash: different draft bodies and tree verification costs prevent attribution of absolute throughput differences to the mapper alone. These are architecture/performance extensions, not new causal mechanistic probes.\n'
 text+='\n## Provenance\n\nMetrics are regenerated from saved per-request JSON and fit summaries by `scripts/report_extensions_20260916.py`. Exact source paths and SHA-256 hashes are saved in `experiments/dflash_extensions_20260916/report_sources.json`; machine-readable metrics are in `report_metrics.json`. The phase-specific experiment manifests retain model paths and pinned implementation hashes.\n'
 docs[phase]=text;tabs[phase]=[(headers,perf),(ch,changes),(co,counts),(ct,costs),(['Dataset','Method','AR TPS','Method TPS','vs AR'],arrows)];allmetrics[phase]=phase_metrics
 (R/f'new_phase{phase}.md').write_text(text)
# Generate compact, multi-page paper appendix tables from exactly the same values.
def esc(s):
 s=str(s);return s.replace('\\','\\textbackslash{}').replace('&','\\&').replace('%','\\%').replace('_','\\_').replace('×',r'$\times$').replace('—','--')
for phase in [1,2]:
 title=f'Additional nonlinear and EAGLE interface experiments'
 tex='\\section{'+title+'}\n\\label{sec:extensions-new}\n'
 # Recipe prose/math retained from markdown before metric definitions; minimal controlled conversion.
 intro=docs[phase].split('## Metric definitions')[0]
 for para in intro.split('\n\n')[2:]:
  if para.startswith('|'):
   continue
  if para.startswith('## '):tex+='\\subsection{'+esc(para[3:])+'}\n';continue
  if para.startswith('$$'):tex+='\\[\n'+para.strip()[2:-2].strip()+'\n\\]\n';continue
  import re
  para=re.sub(r'\*\*([^*]+)\*\*',r'\1',para)
  # Preserve math blocks while escaping prose characters.
  parts=re.split(r'(\$[^$]+\$)',para)
  tex+=''.join(x if x.startswith('$') else esc(x) for x in parts)+'\n\n'
 tex+=('The Phase1 fit uses 4,096 examples, one epoch, global batch eight on two GPUs, AdamW at $10^{-4}$, zero weight decay, clipping at one, seed 42, 5\\% warmup and cosine decay. MLP uses AUF32; EAGLE uses dense prompt-and-response MSE.\n' if phase==1 else 'Both new fits use 16,384 examples, three epochs, 25\\% prompt-and-response MSE, global batch eight on two GPUs, AdamW at $10^{-3}$, seed 42, clipping at one and 5\\% warmup with cosine decay. The old 8k AUF comparator uses $10^{-4}$ and 32 anchors.\n')
 tex+='Mean TPS averages request token rates; pooled TPS divides total returned tokens by total latency. Acceptance is pooled emitted tokens per verification step. Speedups use the same-family native mean TPS. Timings are single passes; fitting excludes collection. EAGLE counters use upstream emitted tokens, while throughput follows the phase-specific returned-output contract.\n'
 # fit table + split wide tables into readable fields
 h,rows=tabs[phase][0]
 reduced=[( ['Dataset','Method','TPS','Pooled','Native ratio','Length'], [[r[i] for i in [0,1,2,3,4,5]] for r in rows]),(['Dataset','Method','Latency (s)','Saving'],[[r[i] for i in [0,1,6,7]] for r in rows])]
 h,rows=tabs[phase][1];reduced.append((['Dataset','New','Reference','TPS change','Length change','Latency saving'],[[r[i] for i in [0,1,2,5,8,9]] for r in rows]))
 reduced+=[(['Dataset','Method','Tokens','Steps','Emitted','Mean (s)','Median (s)','P95 (s)'],tabs[phase][2][1]),tabs[phase][3],tabs[phase][4]]
 for idx,(h,rows) in enumerate(reduced):
  tex+='\n{\\footnotesize\\setlength{\\tabcolsep}{2.5pt}\n\\begin{longtable}{'+('ll'+'r'*(len(h)-2))+'}\n\\caption{Extension '+['throughput and acceptance','cohort latency','change relative to saved controls','token counts and latency distribution','fitting costs','saved AR comparisons'][idx]+'.}\\\\\n\\toprule\n'+' & '.join(esc(v) for v in h)+r' \\'+'\n\\midrule\\endfirsthead\n'+' & '.join(esc(v) for v in h)+r' \\'+'\n\\midrule\\endhead\n'
  for row in rows:tex+=' & '.join(esc(v) for v in row)+r' \\'+'\n'
  tex+='\\bottomrule\n\\end{longtable}}\n'
 tex+='\n'+esc(docs[phase].split('## Interpretation\n\n')[1].split('## Provenance')[0])+'\n'
 if phase==1:tex+='All three EAGLE evaluations are complete. Paired-feature capture wall times were 8.43 minutes for GSM8K, 57.88 minutes for KiCad and 9.00 minutes for NanoCoder; these are additional to the fit-only costs. Saved training response caps are 4,096 tokens; MLP retains BF16 frozen computation with FP32 maps, and EAGLE uses FP32 reconstruction from BF16 features. Both use the final one-epoch checkpoint.\n'
 path=R/('paper/extensions_new.tex' if phase==1 else 'paper/phase2/extensions_new.tex');# Keep the paper equation within the text width.
 import re
 tex=re.sub(r'L_\{MSE\}=.*?\n(?=\\\])',lambda _:r'L_{MSE}=\frac1B\sum_b\frac1{|S_b|}\sum_{p\in S_b}\left[\frac1K\sum_i D(g_i(h^t_{bpi}),h^s_{bpi})+D(\hat c_{bp},c^s_{bp})\right].'+'\n',tex,flags=re.S)
 tex=tex.replace('The target and source process',r'Here $\hat c=N(\sum_iF_i g_i(h_i^t))$ and $c^s=N(\sum_iF_i h_i^s)$. The target and source process')
 path.write_text(tex)
 main=path.parent/'main.tex';s=main.read_text();line='\\input{extensions_new}\n';
 if line not in s:s=s.replace('\\end{document}',line+'\\end{document}')
 main.write_text(s)
 for name in [f'phase{phase}_results.md']:
  p=R/name;s=p.read_text();start='<!-- EXTENSIONS_20260916_START -->';end='<!-- EXTENSIONS_20260916_END -->'
  import re
  s=re.sub(re.escape(start)+'.*?'+re.escape(end)+'\n*','',s,flags=re.S)
  p.write_text(s+'\n\n'+start+'\n'+docs[phase]+'\n'+end+'\n')
(R/'experiments/dflash_extensions_20260916/report_metrics.json').write_text(json.dumps(allmetrics,indent=2)+'\n')
(R/'experiments/dflash_extensions_20260916/report_sources.json').write_text(json.dumps(sources,indent=2)+'\n')
