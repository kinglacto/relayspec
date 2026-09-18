"""Consolidate scoped paper evidence into readable Markdown without changing result values."""
from pathlib import Path
import re,json,hashlib,os
R=Path(__file__).resolve().parents[1];P=R/'paper';audit=[]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def scoped_text(p):
 s=p.read_text()
 if p.name=='2026-09-13_dflash_fivew_mechanism.md':
  s='\n'.join(l for l in s.splitlines() if not re.match(r'^\|\s*kicad\s*\|',l))+'\n'
 if p.name=='2026-09-13_dflash_matched_scaling.md':
  s=s.split('## Repeated frontier timings')[0].rstrip()+'\n'
 return s
def section(p,title=None):
 s=scoped_text(p);s=re.sub(r'^# ', '### ',s,flags=re.M);s=re.sub(r'^## ', '#### ',s,flags=re.M)
 # Convert legacy math delimiters for VS Code's KaTeX preview.
 s=s.replace(r'\[','$$').replace(r'\]','$$').replace(r'\(','$').replace(r'\)','$')
 # Relative links must keep pointing to their original targets after consolidation.
 def link(m):
  label,dest=m.groups()
  if re.match(r'\w+://|/|#',dest):return m.group(0)
  target=(p.parent/dest).resolve();return '['+label+']('+os.path.relpath(target,R)+')'
 s=re.sub(r'\[([^\]]+)\]\(([^ )]+)\)',link,s)
 return '\n\n'+('## '+title+'\n\n' if title else '')+f'Source: [{p.name}]({p.relative_to(R)}).\n\n'+s.strip()+'\n'
def cell(v):
 if v is None:return 'Not measured'
 if isinstance(v,(list,dict)):v=json.dumps(v,ensure_ascii=False)
 return str(v).replace('|',r'\|').replace('\n','<br>')
def table(rows):
 keys=list(dict.fromkeys(k for r in rows for k in r))
 return '\n| '+' | '.join(keys)+' |\n| '+' | '.join(['---']*len(keys))+' |\n'+'\n'.join('| '+' | '.join(cell(r.get(k)) for k in keys)+' |' for r in rows)+'\n'
def nested(v,path=''):
 if isinstance(v,dict):
  for k,x in v.items():yield from nested(x,(path+'.' if path else '')+k)
 elif isinstance(v,list) and any(isinstance(x,(dict,list)) for x in v):
  for i,x in enumerate(v):yield from nested(x,f'{path}[{i}]')
 else:yield {'Measurement':path,'Value':v}
# The paper's explicit scope inventory selects the studies; never glob in excluded work.
names=[]
for line in (P/'data/history/scope_audit.md').read_text().splitlines():
 cols=[c.strip() for c in line.strip('|').split('|')]
 if len(cols)>=3 and cols[1]=='Included':names.append(cols[0])
assert len(names)==41,len(names)
sources=[]
for n in names:
 candidates=[P/'data/history'/n,P/'data/reports'/n,R/'experiment_logs'/n]
 p=next(p for p in candidates if p.exists());sources.append(p)
 audit.append(dict(name=n,source=str(p.relative_to(R)),sha256=digest(p)))
intro='''# Phase 1 — LoRA results

This is the consolidated numerical record for [Phase 1](papers/phase1.pdf). It contains the current matched comparisons and all completed, in-scope historical studies, including negative results. [Phase 1 probes](phase1_probe.md) develops the mechanistic interpretation and preserves its quantitative evidence. [Phase 2 results](phase2_results.md) and [Phase 2 probes](phase2_probe.md) cover cross-model transfer separately.

## How to compare the measurements

- The target remains the task-adapted model unless a row explicitly names a base-target control. A draft-body LoRA is distinct from the target LoRA.
- Current Transformers TPS is the arithmetic mean of per-request rates. Historical serial vLLM rates generally pool output tokens over summed request time. Concurrent TPS divides all returned tokens by workload wall time, including drain. Compare only matched definitions and cohorts.
- Live acceptance includes the verifier contribution where specified: $1+\\text{accepted draft tokens}/\\text{verification steps}$. Offline correct-prefix length excludes that contribution. They are different measurements.
- Native-relative throughput is not AR-relative speedup. Output agreement, repetition uncertainty and dynamic-hook overhead remain qualified in each study. A missing measurement is not inferred from CE, matrix energy or another backend.
- Screening and heldout use different evaluation cohorts. Reused controls and compressed checkpoints are not independent new training runs; fitting time remains inherited where stated.
- Earlier recipes remain separately labelled. The original 25% paired-feature MSE and later MSE50/MSE100 controls are distinct. The excluded sparse MSE configuration, Rust/CS work, stopped repeats and uncompleted probes are not restored as paper evidence.

## Coverage

41 scoped reports; 42 architecture/objective cells; 96 Transformers supervision-budget cells; 24 verified vLLM size/anchor cells; six corrected MSE coverage controls; 52 optimized serving measurements; ten 8B standalone entries; 76 live five-map mechanism rows. Historical controls recur across tables and must not be counted as independent experiments.

## Study index

'''
intro+='\n'.join(f'- [{p.stem}](#study-{i})' for i,p in enumerate(sources,1))+'\n'
results=intro
for i,p in enumerate(sources,1):results+=f'\n<a id="study-{i}"></a>\n'+section(p,f'{i}. {p.stem}')
e=json.loads((P/'data/sweep/evidence.json').read_text())
results+='\n## Complete matched numerical exports\n\nThese tables preserve the paper’s numerical evidence, including fitting costs and metrics omitted from compact log tables. Field names retain their source meaning: `gain` is percent versus native; `ar` is an AR throughput multiplier; `accept` is live acceptance; `fit` is seconds; `gpuh` is GPU-hours. Domain `math` in Phase 1 denotes GSM8K. Missing values are not zero.\n'
for k in ['ablation','scaling','serving','eight_standalone']:
 results+='\n### '+k.replace('_',' ')+'\n'+table(e[k])
probe='''# Phase 1 — mechanistic probes

Companion to [Phase 1 results](phase1_results.md) and [Phase 1 paper](papers/phase1.pdf). This document explains the mechanism and includes all scoped probe tables. Cross-size MSE/AUF comparisons belong in [Phase 2 probes](phase2_probe.md).

## Read the mechanisms in this order

1. **What changes:** five maps alter the target features before the frozen fusion and drafter. Historical fusion-rank experiments instead train a fusion update; these are separate parameterizations.
2. **What compression tests:** preserving a low-rank update can preserve behavior, whereas truncating the whole identity-initialized map deletes the identity path. Weight-energy retention alone does not establish latency retention.
3. **What a constant means:** for correction $c(h)$, let $\\mu=E[c(h)]$. The constant-energy fraction is $\\|\\mu\\|^2/E\\|c(h)\\|^2$. It depends on the sampled distribution and whether positions are prompt or response. It is not the fraction of speedup retained by replacing the correction with $\\mu$.
4. **Why RMSNorm matters:** adding a fixed vector before normalization changes direction in a context-dependent way. Radial versus perpendicular interventions test different components; matched dynamic controls are necessary to separate hook overhead from model behavior.
5. **Why token losses differ:** AUF supervises the currently correct prefix and its first failure. Later positions do not contribute. Energy, CE and fixed-prefix margin probes explain possible behavior; only live measurements establish throughput/latency effects.

The detailed explanation below starts with the five-map study. Historical fusion, constant/bias, reader, target-shift, workload and AUF probes follow with their own recipes and denominators. Null metrics are not measured; stopped extensions are not completed evidence.
'''
probe+=section(R/'wmech.md','Five-map AUF: architecture, interventions, geometry and optimization')
probe_names=['lora_rank','fusion_mechanism','interface_architecture','lora_decisive_controls','workload_transfer','fusion_interpretability','nanocoder_diagnosis','nanocoder_objectives','steering','steering_causality','auf_mapper_probes','fivew_mechanism','reconstruction']
for p in sources:
 if any(p.stem.endswith('_'+n) for n in probe_names):probe+=section(p,'Evidence: '+p.stem)
probe+='\n## Complete live five-map intervention measurements\n\nAll 76 completed in-scope live rows, including timing repeats, acceptance, latency-reduction retention and bootstrap intervals. These are AUF-trained LoRA-interface interventions, not cross-size MSE probes. Source filenames identify repeated trials; they are not additional independently trained models.\n'+table(e['probes'])
probe+='\n## Complete offline quantitative diagnostics\n\nThe following tables retain every scalar and array from the paper’s geometry exports. A dotted measurement name follows the domain, condition and metric hierarchy. Arrays retain their recorded order; `prefix_survival` lists successive proposal positions without the verifier bonus. Finite-difference correlations and CE are offline diagnostics, not latency measurements. Gradient diagnostics describe the tested optimization coordinates and do not prove an optimizer-independent global optimum.\n'
for rel in ['data/history/auf_probe_summary.json','data/sweep/math_geometry.json','data/sweep/nanocoder_geometry.json','data/sweep/math_gradient.json','data/sweep/nanocoder_gradient.json']:
 p=P/rel;v=json.loads(p.read_text());probe+='\n### '+p.stem+'\n\n'+f'Source: [{p.name}]({p.relative_to(R)}).\n'+table(list(nested(v)));audit.append(dict(source=str(p.relative_to(R)),sha256=digest(p)))
for name,text in [('phase1_results.md',results),('phase1_probe.md',probe)]:
 (R/name).write_text(text)
# Preservation check: every source table row must remain verbatim in the consolidated results.
for p in sources:
 for line in scoped_text(p).splitlines():
  if line.startswith('|'):assert line in results,(p,line[:100])
assert len(e['probes'])==76
# Apply the author-approved presentation policy after validating unabridged source coverage.
import importlib.util,sys
spec=importlib.util.spec_from_file_location('agreement_presentation',R/'scripts/consolidate_agreement.py')
module=importlib.util.module_from_spec(spec);saved_argv=sys.argv;sys.argv=['presentation','none'];spec.loader.exec_module(module);sys.argv=saved_argv
for phase,note in [('1',module.NOTE1),('2',module.NOTE2)]:
 for kind in ['results','probe']:
  fp=R/f'phase{phase}_{kind}.md';text=module.md(fp.read_text())
  text=re.sub(r'<!-- AGREEMENT_NOTE -->.*?<!-- /AGREEMENT_NOTE -->\n','',text,flags=re.S)
  head,body=text.split('\n',1)
  fp.write_text(head+'\n\n<!-- AGREEMENT_NOTE -->\n'+note+' [vLLM documentation]('+module.URL+').\n<!-- /AGREEMENT_NOTE -->\n'+body)
out=dict(scope='41 included Phase 1 reports; existing exclusions retained',sources=audit,outputs={n:digest(R/n) for n in ['phase1_results.md','phase1_probe.md','phase2_results.md','phase2_probe.md']},counts={k:len(e[k]) for k in ['ablation','scaling','serving','eight_standalone','probes']},checks=['All scoped report table rows preserved verbatim','All 76 live five-map intervention rows included','All scalar/array entries from five geometry/gradient exports tabulated'])
(R/'papers/markdown_coverage.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out['counts']))
