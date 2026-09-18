"""Pooled emitted-length histogram and survival for complete DFlash cohorts."""
import collections,csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    manifest=json.loads((ROOT/'architecture_manifest.json').read_text())
    probes=json.loads((ROOT/'probe_evaluation_manifest.json').read_text())
    entries=[]
    for f in manifest['fits']:
        for task in f['tasks']:
            entries.append((f.get('eval_node',f['node']),f['cell'],task,f"{f['cell']}_{task}_part0.json"))
    for p in probes['evaluations']:
        cell=f"{probes['parent']}_selected8k_{p['mode']}"
        entries.append((p['node'],cell,probes['task'],f"{cell}_{probes['task']}_part0.json"))
    code_manifest=ROOT/'probe_code_manifest.json'
    if code_manifest.exists():
        code=json.loads(code_manifest.read_text())
        for p in code['evaluations']:
            cell=f"{code['parent']}_selected8k_{p['mode']}"
            entries.append((p['node'],cell,code['task'],f"{cell}_{code['task']}_part0.json"))
    for task in ('math','gsm','code','chat'):
        for method in ('native','initial'):
            entries.append(('node08','T1_'+method,task,f'T1_{method}_{task}_part0.json'))
    references=json.loads((ROOT.parent/'dflash_mse50_20260914/results/table.json').read_text())
    ids={x['task']:x['cohort_ids'] for x in references if x['fit']=='T1_mse50_n8192_e3_lr0.001'}
    table=[];summary=[]
    for node,cell,task,filename in entries:
        path=ROOT/'results'/node/'dflash_phase2_20260913/measurements'/filename
        if not path.exists():continue
        d=json.loads(path.read_text())
        if not d['complete']:continue
        assert not d['preflight'] and len(d['rows'])==128
        assert sorted(x['id'] for x in d['rows'])==ids[task]
        lengths=[n for x in d['rows'] for n in x['emitted_lengths']]
        assert lengths and all(type(n)==int and 1<=n<=16 for n in lengths)
        counts=collections.Counter(lengths);total=len(lengths)
        summary.append(dict(cell=cell,task=task,node=node,verification_steps=total,
                            average_emitted_length=sum(lengths)/total))
        for length in range(1,17):
            table.append(dict(cell=cell,task=task,node=node,emitted_length=length,
                              steps_at_length=counts[length],verification_steps=total,
                              probability=counts[length]/total,
                              survival_probability=sum(counts[n] for n in range(length,17))/total))
    out=ROOT/'results'
    fields=['cell','task','node','emitted_length','steps_at_length','verification_steps','probability','survival_probability']
    with (out/'selected_acceptance_distribution.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(table)
    (out/'selected_acceptance_summary.json').write_text(json.dumps({'definition':'L is runtime-reported emitted length per verification, including correction/bonus. Pool verification steps across all128 requests. P(L>=x) is a survival probability, not per-request averaging. Final-step/EOS/cap accounting follows the recorded upstream runtime. EAGLE excluded because its tree counters have a different representation.','rows':summary},indent=2)+'\n')
    print(len(summary),'complete cohorts;',len(table),'histogram/survival rows')
if __name__=='__main__':main()
