from pathlib import Path
import json,csv
R=Path(__file__).resolve().parent;result=[]
for profile,workers in [('sdpa',3),('sdpa_math',3),('eager',2)]:
 parts=[R/'measurements'/f'math_bfloat16_comparison_comparison_{profile}_part{w}.json' for w in range(workers)]
 if not all(p.exists() for p in parts):continue
 data=[json.loads(p.read_text()) for p in parts]
 if not all(x['complete'] for x in data):continue
 ar=[r for x in data for r in x['methods']['ar']];native=[r for x in data for r in x['methods']['native']]
 assert len(ar)==len(native)==128 and len({r['group_id'] for r in ar})==128
 matches=sum(r['exact_ar_agreement'] for r in native)
 def metrics(rows):
  n=sum(len(r['output_ids']) for r in rows);s=sum(r['seconds'] for r in rows)
  return n/s,n,s
 at,an,asec=metrics(ar);nt,nn,nsec=metrics(native)
 lengths=[v for r in native for v in r['acceptance_lengths']]
 result.append(dict(profile=profile,ar_tokens_per_second=at,native_tokens_per_second=nt,ar_tokens=an,native_tokens=nn,ar_seconds=asec,native_seconds=nsec,exact_agreement=f'{matches}/128',agrees_128_of_128=matches==128,throughput_ratio_native_vs_ar=nt/at,fixed_output_speedup=asec/nsec if matches==128 else None,acceptance_length=sum(lengths)/len(lengths)))
out=R/'results';out.mkdir(exist_ok=True);(out/'gsm8k_comparison.json').write_text(json.dumps(result,indent=2))
if result:
 with (out/'gsm8k_comparison.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
print(json.dumps(result,indent=2))
