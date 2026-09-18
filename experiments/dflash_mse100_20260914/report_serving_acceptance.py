"""Derive scheduler acceptance survival from before/after per-position counters."""
import csv
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    manifest=json.loads((ROOT/'graph_benchmark_manifest.json').read_text());rows=[];summaries=[]
    for c in manifest['cells']:
        if c['method']=='ar':continue
        p=ROOT/'results'/c['node']/'dflash_mse100_20260914/graph_serving_measurements'/f"{c['method']}_c{c['clients']}.json"
        if not p.exists():continue
        d=json.loads(p.read_text())
        if not d.get('complete'):continue
        assert d['timing_valid'] and not d['preflight'] and len(d['rows'])==512
        before=d['before']['counts'];after=d['after']['counts'];counts=d['acceptance_counters'];steps=counts['num_drafts'];assert steps>0
        end=after['num_accepted_tokens_per_pos'];start=before.get('num_accepted_tokens_per_pos',[0]*len(end));assert len(start)==len(end)
        accepted=[b-a for a,b in zip(start,end)];assert all(0<=x<=steps for x in accepted)
        assert all(a>=b for a,b in zip(accepted,accepted[1:])), 'Acceptance is not a contiguous prefix; cannot derive this histogram'
        assert sum(accepted)==counts['num_accepted_tokens']
        survival_counts=[steps]+accepted+[0]
        for i in range(len(survival_counts)-1):
            rows.append(dict(method=c['method'],clients=c['clients'],node=c['node'],emitted_length=i+1,steps_at_length=survival_counts[i]-survival_counts[i+1],verification_steps=steps,probability=(survival_counts[i]-survival_counts[i+1])/steps,survival_probability=survival_counts[i]/steps))
        output=sum(len(x['output_ids']) for x in d['rows'])
        summaries.append(dict(method=c['method'],clients=c['clients'],verification_steps=steps,accepted_draft_tokens=sum(accepted),scheduler_acceptance=1+sum(accepted)/steps,reported_output_tokens=output,reported_tokens_per_verification=output/steps,scheduler_emitted_minus_output_tokens=steps+sum(accepted)-output))
    out=ROOT/'results';fields=['method','clients','node','emitted_length','steps_at_length','verification_steps','probability','survival_probability']
    with (out/'serving_acceptance_distribution.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    (out/'serving_acceptance_summary.json').write_text(json.dumps({'definition':'Scheduler L=1+accepted draft tokens in one verification. P(L>=j+1)=accepted position-j count/verification steps. Counts include the conventional correction/bonus; EOS/cap trimming can make actual reported output tokens smaller. This is separate from standalone runtime emitted-length statistics.','rows':summaries},indent=2)+'\n')
    print(len(summaries),'serving acceptance cohorts;',len(rows),'histogram rows')

if __name__=='__main__':main()
