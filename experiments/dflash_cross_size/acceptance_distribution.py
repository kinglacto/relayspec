"""Exact histogram of recorded verification attempts, from survival counters."""
import csv,json
from pathlib import Path
R=Path(__file__).resolve().parent

def main():
 metrics=json.loads((R/'results/metrics.json').read_text());out={}
 for row in metrics['rows']:
  name=row['name']
  if name=='ar8':continue
  tag='equivalence_full' if name=='native8' else 'revalidate_full'
  n=accepted=0;survival=[0]*15;cold=0
  for p in (R/'artifacts/sweep/measurements'/tag).glob('worker_*/'+name+'-r0.summary.json'):
   d=json.loads(p.read_text());a={x['name']:x for x in d['metrics_after']};b={x['name']:x for x in d['metrics_before']}
   def delta(k):return a['vllm:'+k]['value']-b['vllm:'+k]['value']
   n+=delta('spec_decode_num_drafts');accepted+=delta('spec_decode_num_accepted_tokens')
   key='vllm:spec_decode_num_accepted_tokens_per_pos'
   for i,(x,y) in enumerate(zip(a[key]['values'],b[key]['values'])):survival[i]+=x-y
   raw=[json.loads(l) for l in p.with_suffix('').with_suffix('.jsonl').read_text().splitlines()]
   cold+=sum(x['cold_wall_seconds'] is not None for x in raw)
  hist=[n-survival[0]]+[survival[i-1]-survival[i] for i in range(1,15)]+[survival[-1]]
  assert len(hist)==16 and min(hist)>=0 and sum(hist)==n
  assert sum(i*v for i,v in enumerate(hist))==accepted==sum(survival)
  assert n>=row['verification_iterations']
  out[name]={'verification_attempts':n,'measured_verification_iterations':row['verification_iterations'],'extra_attempt_iterations':n-row['verification_iterations'],'cold_repeated_requests':cold,'accepted_draft_tokens':accepted,'mean_length_including_bonus':1+accepted/n,'histogram_draft_tokens_0_to_15':hist,'percent_length_1_to_16':[100*x/n for x in hist]}
 result={'scope':'128 prompts; subtract pre-measurement snapshots to exclude warmup/reference requests; includes cold attempts plus their warmed repetitions. Not an exact histogram of only timed attempts. Length means accepted draft tokens + 1 bonus convention, not guaranteed emitted length after EOS/cap clipping.','formula':'For K accepted draft tokens: H0=N-C1; Hk=Ck-C(k+1) for 1<=k<15; H15=C15. Displayed length L=K+1.','pipelines':out}
 (R/'results/acceptance_distribution.json').write_text(json.dumps(result,indent=2)+'\n')
 with (R/'results/acceptance_distribution.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['pipeline','accepted_draft_tokens','length_including_bonus','count','percent','includes_cold_attempts'])
  for name,d in out.items():
   for k,(count,pct) in enumerate(zip(d['histogram_draft_tokens_0_to_15'],d['percent_length_1_to_16'])):w.writerow([name,k,k+1,count,pct,True])
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(10,4.8))
 names=[('native8','Native 8B drafter')]+[(f'C_l4096_n{n}_added_linear',f'Mapper: {n:,} examples') for n in [1024,4096,8192,16384]]
 for name,label in names:ax.plot(range(1,17),out[name]['percent_length_1_to_16'],marker='o',markersize=4,label=label,linewidth=1.6)
 ax.set(xlabel='Acceptance length (accepted draft tokens + 1)',ylabel='Verification attempts (%)',xticks=range(1,17),title='Qwen3-8B target: native versus linear context mappers')
 ax.grid(alpha=.2);ax.legend(fontsize=9,ncol=2)
 fig.text(.5,.015,'128 NuminaMath prompts · Warmup excluded · Cold measurement attempts included',ha='center',fontsize=9)
 fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(R/'results/acceptance_distribution.svg');fig.savefig(R/'results/acceptance_distribution.png',dpi=160);plt.close(fig)
 for length in range(16):print(length+1,*[round(out[n]['percent_length_1_to_16'][length],2) for n,_ in names])
 print('means',[(label,round(out[name]['mean_length_including_bonus'],3),out[name]['extra_attempt_iterations']) for name,label in names])
if __name__=='__main__':main()
