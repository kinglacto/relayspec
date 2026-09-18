"""Complete T1 AR/native/untrained-interface controls, no inferred missing rows."""
import json
import statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    root=ROOT/'results/node08/dflash_phase2_20260913/measurements'
    expected={t:sorted(x['id'] for x in json.loads((ROOT.parent/f'dflash_phase2_20260913/data/workloads/qwen/{t}_confirmation.json').read_text())) for t in ('math','gsm','code','chat')}
    data={};rows=[];status=[]
    for t in expected:
        for method in ('ar','native','initial'):
            p=root/f'T1_{method}_{t}_part0.json'
            d=json.loads(p.read_text()) if p.exists() else None
            done=bool(d and d.get('complete'))
            status.append({'task':t,'method':method,'complete':done,'saved_prompts':len(d['rows']) if d else 0})
            if not done:continue
            assert not d['preflight'] and d['cap']==2048 and len(d['rows'])==128
            assert sorted(x['id'] for x in d['rows'])==expected[t]
            xs=d['rows'];lengths=[v for x in xs for v in x['emitted_lengths']]
            assert all(x['seconds']>0 for x in xs)
            row=dict(method=method,task=t,prompts=128,node='node08',mean_tps=statistics.mean(len(x['output_ids'])/x['seconds'] for x in xs),request_seconds=sum(x['seconds'] for x in xs),acceptance=statistics.mean(lengths) if lengths else 1. if method=='ar' else None,outputs={x['id']:x['output_ids'] for x in xs})
            assert row['acceptance'] is not None
            data[method,t]=row
    for (method,t),row in data.items():
        for name in ('native','ar'):
            ref=data.get((name,t))
            if ref:
                row['tps_ratio_vs_'+name]=row['mean_tps']/ref['mean_tps']
                row['latency_ratio_vs_'+name]=ref['request_seconds']/row['request_seconds']
                row['exact_vs_'+name]=sum(x==ref['outputs'][i] for i,x in row['outputs'].items())
        rows.append({k:v for k,v in row.items() if k!='outputs'})
    out=ROOT/'results';(out/'controls.json').write_text(json.dumps({'rows':rows,'status':status},indent=2)+'\n')
    lines=['# T1 baseline and initializer controls','','All complete128-prompt cohorts use the same base8B target and standalone Transformers runtime. Initial means an untrained Xavier-initialized five-map interface with the frozen4B drafter; it is not an untrained target. AR ratios are descriptive when outputs differ; native-relative comparisons have explicit output agreement counts. No training time is charged for these controls.','',
           '| Task | Method | Mean TPS | Acceptance | TPS ratio / native | Observed TPS ratio / AR | Exact / native | Exact / AR |','|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        fmt=lambda k:f'{r[k]:.4f}' if k in r else 'pending'
        lines.append('| '+' | '.join([r['task'],r['method'],fmt('mean_tps'),fmt('acceptance'),fmt('tps_ratio_vs_native'),fmt('tps_ratio_vs_ar'),str(r.get('exact_vs_native','pending')),str(r.get('exact_vs_ar','pending'))])+' |')
    lines+=['',f"{sum(x['complete'] for x in status)}/12 complete control cohorts.",'']
    for x in status:
        if not x['complete']:lines.append(f"- {x['task']} / {x['method']}: pending ({x['saved_prompts']}/128 saved).")
    (out/'controls.md').write_text('\n'.join(lines)+'\n')
    print(sum(x['complete'] for x in status),'/12 complete controls')

if __name__=='__main__':main()
