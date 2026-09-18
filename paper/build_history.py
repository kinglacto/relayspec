"""Restore all scoped historical LoRA table cells without changing their values."""
from pathlib import Path
import hashlib,json,re,statistics
from history_format import tables,tex
P=Path(__file__).resolve().parent
D=P/'data/history'
entries=json.loads((D/'manifest.json').read_text())
out=[r'\clearpage\section{Complete historical LoRA results}\label{app:historytables}',r'These tables preserve earlier completed studies, including negative results. They are not additional cells of the main matched architecture sweep. Each native denominator belongs to its own target, cohort and timing trial. Repeated controls are not independent runs. Screening and heldout denote different test cohorts; neither is training data. Historical standalone vLLM throughput is total output tokens divided by summed warm request time, whereas the main Transformers tables use mean per-request throughput unless explicitly marked pooled. Concurrent throughput divides total output tokens by workload makespan. Fixed-prefix draft length excludes the verifier token; live acceptance includes it where indicated. Matrix energy, CE retention and latency retention are distinct quantities. A missing metric is not inferred from another metric. Parent fitting costs remain inherited for interventions without retraining.']
audit=[]
for e in sorted(entries,key=lambda e:e['name']):
 p=D/e['name'];s=p.read_text();assert hashlib.sha256(p.read_bytes()).hexdigest()==e['sha256']
 tt=tables(s);title=s.splitlines()[0].lstrip('# ')
 out.append(r'\clearpage\subsection{'+tex(title)+r'}\label{study:'+p.stem+'}')
 # Readable source study identity without private paths.
 out.append(r'\noindent\textit{Historical study date:} '+p.name[:10]+'.')
 opening=s.split('\n\n')[1]
 if opening.startswith('#'):opening=s.split('\n\n')[2]
 # Do not copy operational paths. For the two newly restored studies use their full scientific recipe.
 if p.name.endswith('body_decay.md'):
  opening='Body rank16/alpha32 on all attention and MLP projections, frozen fusion and norms; 4,587,520 parameters. 4,096 cached trajectories per domain, 4,096 response cap, eight anchors, 2,000 updates (16,000 presentations), global batch eight on two L40S GPUs, seed42, AdamW LR1e-4, 100-step warmup/cosine. Decay is exp(-(j-1)/7) over all valid proposal labels, normalized by weight sum. Final checkpoint; 128 heldout prompts, vLLM, caps2,048/8,192/2,048. Controls are inherited and all384 new outputs match target references.'
 if p.name.endswith('joint_auf.md'):
  opening='Joint fusion-r56/alpha56 and body-r16/alpha32, 5,447,680 parameters; 4,096 unique trajectories per domain, 4,096 response cap, eight anchors, AUF, 2,000 updates (16,000 presentations), seed42, AdamW LR1e-4, batch eight on two L40S GPUs. Final checkpoint, frozen target, embedding/head and norms. Same128 heldout vLLM prompts per domain; caps2,048/8,192/2,048. Inherited body controls; all384 joint outputs match target references. Joint initialization has an extra adapter, so this is not a loss-only comparison.'
 out.append(tex(opening))
 for k,t in enumerate(tt):
  n=len(t['header']);weights=[min(25,max(7,statistics.median(len(r[j]) for r in t['rows']),len(t['header'][j])*.4)) for j in range(n)]
  widths=[v/sum(weights)*(5.5-(n-1)*.045) for v in weights]
  spec='@{}'+''.join(r'>{\raggedright\arraybackslash}p{'+f'{w:.3f}'+'in}' for w in widths)+'@{}'
  out.extend([r'\begingroup\scriptsize\setlength{\tabcolsep}{1.6pt}\renewcommand{\arraystretch}{1.18}\setlength{\emergencystretch}{1em}',r'\begin{longtable}{'+spec+'}',r'\caption{'+tex(title)+': '+tex(t['section'])+r'.}\\'])
  head=' & '.join(tex(h) for h in t['header'])+r' \\'
  out.extend([r'\toprule',head,r'\midrule\endfirsthead',r'\toprule',head,r'\midrule\endhead',r'\bottomrule\endfoot'])
  out.extend(' & '.join(tex(c) for c in row)+r' \\' for row in t['rows'])
  out.extend([r'\end{longtable}',r'\endgroup'])
 audit.append(dict(e,tables=len(tt),rows=sum(len(t['rows']) for t in tt),cells=tt))
# Quantitative AUF geometry is in the frozen JSON, beyond its compact report table.
probe=json.loads((D/'auf_probe_summary.json').read_text())
def extra_table(title,header,rows):
 n=len(header);width=(5.5-(n-1)*.045)/n
 out.extend([r'\begingroup\scriptsize\setlength{\tabcolsep}{1.6pt}',r'\begin{longtable}{@{}'+''.join(r'>{\raggedright\arraybackslash}p{'+f'{width:.3f}'+r'in}' for _ in header)+'@{}}',r'\caption{'+tex(title)+r'.}\\',r'\toprule',' & '.join(tex(c) for c in header)+r' \\',r'\midrule\endfirsthead',r'\toprule',' & '.join(tex(c) for c in header)+r' \\',r'\midrule\endhead',r'\bottomrule\endfoot'])
 out.extend(' & '.join(tex(c) for c in row)+r' \\' for row in rows)
 out.extend([r'\end{longtable}',r'\endgroup'])
out.append(r'\clearpage\subsection{AUF geometry, margins and prefix survival}')
out.append(r'The following are fixed-prefix diagnostics, not live timings. Mean-energy fractions measure the squared constant component of corrections, separately on training and heldout response positions. Top-two weight energy concerns the matrix, not its feature outputs. Mean length-gain retention is $(L_{\rm mean}-L_0)/(L_{\rm full}-L_0)$. Confidence intervals resample whole heldout prefixes. Fixed-competitor correlations hold the native competing token fixed; maximum-competitor correlations allow the competitor to change. A positive predicted margin change does not guarantee correction of the first failure or preservation of earlier slots.')
grows=[];frows=[];srows=[]
for d,v in probe['domains'].items():
 for name,g in v['geometry'].items():
  grows.append([d,name]+[f'{100*g[k]:.3f}' for k in ['training_mean_energy_fraction','heldout_mean_energy_fraction','weight_top2_energy_fraction','mean_retained_incremental_length_gain']]+[' / '.join(f'{z:.4f}' for z in g['length_gain_ci95_prefix_bootstrap'])])
  f=g['quantized_finite_difference'];frows.append([d,name,str(f['native_failure_anchors']),f"{f['predicted_vs_actual_fixed_competitor_margin_correlation']:.4f}",f"{f['predicted_vs_actual_max_competitor_margin_correlation']:.4f}",f"{f['sign_prediction_accuracy_fixed_competitor']:.4f}",str(f['predicted_positive_but_not_prefix_repaired'])])
 for name,m in v['metrics'].items():
  srows.append([d,name,f"{m['top1_fraction']:.4f}",f"{m['mean_target_margin']:.4f}"]+[f"{m['prefix_survival'][j-1]:.4f}" for j in [1,4,8,15]])
extra_table('AUF response geometry (percentages) and full-minus-native draft-length intervals',['Domain','Source','Train mean %','Heldout mean %','Top-two weight %','Mean length gain %','Full length gain 95% CI'],grows)
extra_table('Quantized finite differences at correction scales plus/minus 0.01',['Domain','Source','Native failures','Fixed rival corr.','Max rival corr.','Sign accuracy','Positive but unrepaired'],frows)
extra_table('Pooled correction-mean cosine across domains',['Domain pair','Cosine'],[[k,f'{v:.4f}'] for k,v in probe['pooled_cross_domain_mean_cosines'].items()])
extra_table('Fixed-prefix agreement, target margin and survival probabilities; no verifier bonus',['Domain','Condition','Top1','Margin','P(L>=1)','P(L>=4)','P(L>=8)','P(L>=15)'],srows)
# Full 15-slot arrays and unrounded scalars are packaged in the JSON.

(P/'generated/history_results.tex').write_text('\n'.join(out)+'\n')
(D/'coverage.json').write_text(json.dumps(audit,indent=2))
print('Historical LoRA:',len(audit),'reports,',sum(e['tables'] for e in audit),'tables,',sum(e['rows'] for e in audit),'rows')
