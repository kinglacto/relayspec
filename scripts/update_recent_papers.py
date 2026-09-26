"""Rebuild recent-experiment supplements from saved reports and raw measurements."""
from pathlib import Path
import json, re, statistics, hashlib
R=Path(__file__).resolve().parents[1]
M=R/'experiments/dflash_transformers_20260912/measurements'
sources={}
def read(p):
 sources[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest()
 return p.read_text()
def tables(s):
 return re.findall(r'(?m)^\|.*\n\|[ :|\-]+\n(?:\|.*\n)+',s)
def esc(s):
 s=re.sub(r'\*\*(.*?)\*\*',r'\1',s)
 return s.replace('\\',r'\textbackslash{}').replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#').replace('×',r'$\times$').replace('—','--')
def tex(md):
 out=[]; lines=md.splitlines();i=0
 while i<len(lines):
  l=lines[i]
  if l.startswith('|'):
   rows=[]
   while i<len(lines) and lines[i].startswith('|'):
    z=[x.strip() for x in lines[i].strip('|').split('|')]
    if not all(re.fullmatch(r'[:\- ]+',x) for x in z):rows.append(z)
    i+=1
   out.append(r'\par\medskip\noindent\resizebox{\linewidth}{!}{\begin{tabular}{'+'l'*len(rows[0])+r'}\toprule'+'\n')
   for j,row in enumerate(rows):out.append(' & '.join(map(esc,row))+r' \\'+'\n'+(r'\midrule'+'\n' if j==0 else ''))
   out.append(r'\bottomrule\end{tabular}}\par\medskip'+'\n');continue
  if l.startswith('#'):out.append('\\'+('section' if l.startswith('# ') else 'subsection')+'{'+esc(l.lstrip('# '))+'}\n')
  else:out.append(esc(l)+'\n')
  i+=1
 return ''.join(out)
def table(headers,rows):return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)+'\n'
def load(pat,method):
 rows=[]
 for p in sorted(M.glob(pat)):
  d=json.loads(read(p));assert d['complete']; rows+=d['methods'].get(method,[])
 assert len(rows)==128 and len({x['group_id'] for x in rows})==128,(pat,method,len(rows))
 return rows
def metrics(rows):
 ts=sum(x['seconds'] for x in rows);n=sum(len(x['output_ids']) for x in rows);a=[v for x in rows for v in x.get('acceptance_lengths',[])]
 return statistics.mean(len(x['output_ids'])/x['seconds'] for x in rows),n/ts,statistics.mean(a) if a else 0,ts,n
small=read(R/'small_scaling.md');st=tables(small);eagle=read(R/'eagle_auf_results.md')
p1='# Completed late experiments: Phase 1\n\nThese additions retain the original measured settings and do not replace earlier timing passes. All benchmark rows are complete 128-prompt cohorts. Mean TPS averages request rates; pooled TPS divides total tokens by summed generation time. Acceptance pools emitted lengths over verification steps, including the bonus token. Fit times exclude collection and evaluation.\n\n## Small-data AUF scaling\n\nFive identity-initialized maps, one epoch, LR 1e-4, 32 response anchors, global batch eight, seed 42. Nested saved subsets use the original Transformers caps (GSM8K/NanoCoder 2,048; KiCad 8,192). Native controls are 127.13, 150.21 and 163.34 TPS respectively. The fifteen fits complement the existing 4k--16k presentation and anchor-budget study; examples and optimization steps change together.\n\n'+st[1]
native={'math':219.7874,'gsm':177.94,'code':151.63,'chat':89.50}
srows=[]
for line in st[2].splitlines()[2:]:
 c=[v.strip() for v in line.strip('|').split('|')];c.insert(5,f'{100*(float(c[4])/native[c[0]]-1):+.2f}%');srows.append(c)
st[2]=table(['Task','Examples','Fit (s)','Evaluated','TPS','Gain vs native','Acceptance','Mean tokens'],srows)
p2='# Completed late experiments: Phase 2\n\n## T1 small-data reconstruction scaling\n\nFive Xavier rectangular maps; normalized layer-plus-context MSE, 25% prompt-and-response positions, three epochs, LR 1e-3, global batch eight, seed 42. Reuse the original saved features and final checkpoints. Each of five fits is evaluated on four unchanged 128-prompt Transformers task cohorts with a 2,048-response-token cap. Fit time is shared across the four tasks, not four independent fits. These rows extend rather than replace the existing 4k/8k/16k coverage study.\n\n'+st[2]+'\nMath/GSM8K improve rapidly at small sample counts; Code/Chat continue benefiting at larger counts. These measurements are not a fitted scaling law or a fixed-compute comparison.\n'
p1+='\n## EAGLE AUF: completed three-domain extension\n\nThree identity-initialized 2,560-square maps (19,660,800 parameters) precede frozen fusion and are folded into it at export. Targets retain their domain LoRA. Fits use 4,096 cached examples, one epoch, 512 updates, global batch eight, LR 1e-4, 5% warmup/cosine decay, seed 42, and up to 32 anchors with eight recurrent predictions each. This custom recurrent AUF implementation includes the first incorrect prediction and masks subsequent positions. Unsupported reduced-head labels terminate the path without a CE term. Eight example-normalized losses are averaged per step. Frozen computation is BF16 and trainable maps are FP32. No MSE or positional decay is added. Evaluation uses Transformers, BF16, one L40S per stream, greedy nonthinking, tree budget 60/depth 7/top-k 10 and the original 2,048/8,192/2,048 caps. Saved EAGLE-native and AR controls are reused.\n\n'
for title,t in zip(['Throughput','Controls','Previous MSE comparison','Counts and latency','Recipe','Fit diagnostics'],tables(eagle)):
 if title=='Recipe':continue
 p1+='### '+title+'\n\n'+t
p1+='\nAUF versus the earlier MSE fit changes supervision and gradient paths; it is not a perfectly isolated scalar-loss comparison. The earlier MSE appendix remains a separately labeled negative comparison.\n\n## Response-cap and precision checks\n\nThe same canonical 4,096-example, one-epoch AUF32 five-map checkpoints are reused. Only evaluation cap/precision changes; no retraining. Timing synchronizes the generation call and excludes model loading, warmup, subsequent CPU token conversion and text decoding. A response cap is a maximum, not a forced output length.\n\n'
rows=[]
for domain in ['math','nanocoder','kicad']:
 for cap in [2048,8192]:
  if cap==8192 and domain!='kicad': pats=['%s_bfloat16_full_cap8192_20260919_part*.json'%domain]*2
  elif cap==2048 and domain=='kicad':pats=['kicad_bfloat16_full_native_cap2048_part*.json','kicad_bfloat16_full_auf_cap2048_part*.json']
  else:pats=[f'{domain}_bfloat16_full_rerun_baselines_part*.json',f'{domain}_bfloat16_full_rerun_architectures_part*.json']
  n=metrics(load(pats[0],'native'));a=metrics(load(pats[1],'maps_full'))
  rows.append([domain,cap,f'{n[0]:.2f}',f'{a[0]:.2f}',f'{a[0]/n[0]:.4f}',f'{n[2]:.4f}',f'{a[2]:.4f}',f'{a[3]:.2f}'])
p1+=table(['Domain','Cap','Native TPS','AUF TPS','vs native','Native length','AUF length','AUF total seconds'],rows)
p1+='GSM8K and NanoCoder stop below 2,048 tokens (maxima 470 and 796). Their new cap-8,192 runs use four shards instead of eight; each request still uses one GPU. Acceptance is unchanged. TPS changes across separate timing passes are not evidence of a cap-induced acceleration. KiCad does reach the cap; its two cap settings are distinct workloads, and the measured gain is larger at 2,048.\n\n'
rows=[]
for dtype,pat in [('BF16','kicad_bfloat16_full_rerun_'),('FP32','kicad_float32_full_fp32_full128_8k_part*.json')]:
 data={m:metrics(load(pat+('architectures_part*.json' if m=='maps_full' else 'baselines_part*.json') if dtype=='BF16' else pat,m)) for m in ['ar','native','maps_full']}
 for m,v in data.items():rows.append([dtype,m,f'{v[0]:.2f}',f'{v[1]:.2f}',f'{v[2]:.4f}' if m!='ar' else 'n/a',f'{v[0]/data["ar"][0]:.4f}',f'{v[0]/data["native"][0]:.4f}',v[4],f'{v[3]:.2f}'])
p1+='### KiCad precision, 128 prompts and 8,192 cap\n\n'+table(['Precision','Method','Mean TPS','Pooled TPS','Length','vs AR','vs native','Tokens','Total seconds'],rows)
p1+='All FP32 rows use the complete 128-prompt run, not the earlier small diagnostics. The checkpoint and adapted target are unchanged. Precision changes computation cost and can change greedy trajectories; timing alone is not a correctness test.\n\n'
d=json.loads(read(R/'experiments/kicad_erc_accuracy_20260918/results/erc8192.json'))
p1+='### KiCad publisher ERC scoring\n\nUnchanged publisher ERC v2 at revision ba1878e0777bf02c22bcef1c3e9b79095181d455 scores the saved BF16, cap-8,192 outputs. ERC is a netlist structural/electrical-rule heuristic, not task-level functional correctness or a human semantic audit. Threshold counts and the verifier valid flag measure different properties.\n\n'+table(['Method','N','Mean ERC','ERC > 0.7','ERC > 0.4','Valid','Cap stops'],[[m,v['count'],f'{v["mean_erc"]:.4f}',v['erc_over_0_7'],v['erc_over_0_4'],v['valid'],v['finish_reasons'].get('length',0)] for m,v in d['summary'].items()])
p1+='Interrupted 32k retries and partial KiCad intervention cohorts are not presented as completed benchmarks. The stopped-probe inventory remains separate.\n'
for phase,md in [(1,p1),(2,p2)]:
 path=R/f'phase{phase}_recent_results.md';path.write_text(md)
 root=R/f'phase{phase}_results.md';s=root.read_text();s=s.split('\n<!-- RECENT_COMPLETED_START -->')[0];root.write_text(s+'\n<!-- RECENT_COMPLETED_START -->\n'+md+'<!-- RECENT_COMPLETED_END -->\n')
 pd=R/('paper' if phase==1 else 'paper/phase2');rendered=tex(md)
 if phase==1: rendered=rendered.replace('\\subsection{Throughput}', '\\input{eagle_auf_objective}\n\\subsection{Throughput}')
 (pd/'recent_completed.tex').write_text(rendered);main=pd/'main.tex';s=main.read_text();s=s.replace('\\end{document}','\\input{recent_completed}\n\\end{document}') if '\\input{recent_completed}' not in s else s;main.write_text(s)
(R/'papers/recent_results_sources.json').write_text(json.dumps(sources,indent=2)+'\n')
