"""Full saved-output comparison; no numerical-disagreement waiver."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    base=ROOT/'results/node08/dflash_phase2_20260913/measurements'
    refs={}
    for method in ('ar','native'):
        for task in ('math','gsm','code','chat'):
            p=base/f'T1_{method}_{task}_part0.json'
            if not p.exists():continue
            d=json.loads(p.read_text());assert d['complete'] and len(d['rows'])==128
            refs[method,task]={x['id']:x['output_ids'] for x in d['rows']}
    cohorts=[];events=[];hashes={}
    for p in (ROOT/'results').glob('node*/dflash_phase2_20260913/measurements/T1*.json'):
        if not any(s in p.name for s in ('selected','mse100','native_','initial_')):continue
        d=json.loads(p.read_text());task=d['task']
        if not d.get('complete') or len(d['rows'])!=128:continue
        source=str(p.relative_to(ROOT));hashes[source]=hashlib.sha256(p.read_bytes()).hexdigest()
        out={x['id']:x['output_ids'] for x in d['rows']};assert len(out)==128
        c={'source':source,'task':task,'total':128}
        for method in ('ar','native'):
            ref=refs.get((method,task))
            if ref is None:continue
            assert set(out)==set(ref)
            c['exact_vs_'+method]=sum(out[i]==ref[i] for i in out)
            for identifier in out:
                a,b=ref[identifier],out[identifier]
                if a==b:continue
                j=next((i for i,(u,v) in enumerate(zip(a,b)) if u!=v),min(len(a),len(b)))
                events.append({'source':source,'reference':method,'task':task,'id':identifier,'first':j,
                               'reference_token':a[j] if j<len(a) else None,'output_token':b[j] if j<len(b) else None,
                               'reference_length':len(a),'output_length':len(b)})
        cohorts.append(c)
    for p in base.glob('T1_*.json'):
        if p.name.startswith(('T1_ar_','T1_native_')):hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    result={'cohorts':cohorts,'disagreements':events,'source_sha256':hashes,
            'qualification':'Exact native agreement supports matched-output native comparisons. AR differences are not automatically waived by small-check BF16 traces. AR timing ratios remain descriptive, not certified identical-output acceleration.'}
    (ROOT/'validation/full_standalone_output_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Full standalone output audit','',result['qualification'],'',
           '| Cohort | Task | Exact vs native /128 | Exact vs AR /128 |','|---|---|---:|---:|']
    for c in cohorts:lines.append(f"| {Path(c['source']).stem} | {c['task']} | {c.get('exact_vs_native','pending')} | {c.get('exact_vs_ar','pending')} |")
    (ROOT/'results/standalone_output_agreement.md').write_text('\n'.join(lines)+'\n')
    print(len(cohorts),'complete cohorts;',sum(c.get('exact_vs_native',0) for c in cohorts),'exact native comparisons')

if __name__=='__main__':main()
