"""Only completed cohorts; keep diagnostic, request and server statistics separate."""
from shared import *
import statistics
rows=[]
for folder in ['serving_measurements','intervention_measurements']:
 for p in sorted((HERE/folder).glob('*.json')):
  x=read(p)
  if not x.get('complete') or x.get('timing_valid') is False:continue
  rr=x['rows'];tokens=sum(len(r['output_ids']) for r in rr);seconds=sum(r['seconds'] for r in rr);lengths=[n for r in rr for n in r.get('emitted_lengths',[])]
  rows.append({'source':str(p.relative_to(ROOT)),'sha256':sha(p),'variant':x.get('variant',x.get('method')),'task':x.get('task','mixture'),'clients':x.get('clients',1),'requests':len(rr),'tokens':tokens,'request_seconds':seconds,'pooled_request_tps':tokens/seconds,'mean_request_tps':statistics.mean(len(r['output_ids'])/r['seconds'] for r in rr),'aggregate_server_tps':tokens/x['elapsed_seconds'] if 'elapsed_seconds' in x else None,'acceptance':statistics.mean(lengths) if lengths else None,'native_exact':sum(r.get('native_exact',False) for r in rr) if lengths else None})
put(HERE/'results/summary.json',{'rows':rows,'note':'Missing values are not estimated; serving agreement/counters require matched-arm audit.'})
lines=['# Joint completion results','','Only complete, timing-valid measurements. Pooled request and aggregate serving TPS are distinct.','','| Variant | Task | Clients | N | Pooled request TPS | Mean request TPS | Aggregate server TPS | Acceptance | Native exact |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append('| '+' | '.join(str(r[k]) for k in ['variant','task','clients','requests','pooled_request_tps','mean_request_tps','aggregate_server_tps','acceptance','native_exact'])+' |')
(HERE/'results/table.md').write_text('\n'.join(lines)+'\n')
print('complete cohorts',len(rows))
p=HERE/'results/diagnostics.json'
if p.exists() and read(p).get('complete'):
 import collections
 groups=collections.defaultdict(list)
 for r in read(p)['rows']:groups[r['task'],r['variant']].append(r)
 summary=[]
 for (task,variant),rr in sorted(groups.items()):
  blocks=[b for r in rr for b in r['blocks']];valid=sum(sum(b['valid']) for b in blocks);ce=sum(sum(v*c for v,c in zip(b['valid'],b['ce'])) for b in blocks)
  prefixes=[]
  for b in blocks:
   k=0
   for v,c in zip(b['valid'],b['correct']):
    if not v:continue
    if not c:break
    k+=1
   prefixes.append(k)
  summary.append(dict(task=task,variant=variant,examples=len(rr),blocks=len(blocks),ordinary_CE=ce/valid,AUF_support_fraction=sum(sum(b['auf_support']) for b in blocks)/valid,mean_correct_prefix=statistics.mean(prefixes),prompt_context_error=statistics.mean(r['segments']['prompt']['context_relative_mse'] for r in rr),response_context_error=statistics.mean(r['segments']['response']['context_relative_mse'] for r in rr)))
 put(HERE/'results/diagnostic_summary.json',summary)
 text=['# Held-out common-input diagnostics','','Teacher-forced block prefixes are not measured deployment acceptance. Context errors average records equally within each segment; CE and support pool valid labels. No training or checkpoint selection occurs.','','| Task | Variant | Examples | Blocks | Full CE | AUF support fraction | Correct prefix | Prompt context error | Response context error |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in summary:text.append('| '+' | '.join(str(r[k]) for k in ['task','variant','examples','blocks','ordinary_CE','AUF_support_fraction','mean_correct_prefix','prompt_context_error','response_context_error'])+' |')
 (HERE/'results/diagnostics.md').write_text('\n'.join(text)+'\n')
