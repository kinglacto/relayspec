from common import *
def read_rows(folder):
 ps=sorted(folder.glob('*part*.json')) or sorted(folder.glob('*.json'))
 rows=[x for p in ps for x in json.loads(p.read_text())['rows']];assert len(rows)==128 and len({x['group_id'] for x in rows})==128;return rows
def main():
 parent=R.parent/'dflash_lora_rank_20260907';result={}
 for target in ['base','adapted']:
  ar=read_rows(parent/f'measurements/confirmation_{target}_full_ar');orig=read_rows(parent/f'measurements/confirmation_{target}_full_original')
  ta=sum(x['seconds'] for x in ar);to=sum(x['seconds'] for x in orig);out={}
  sets={'original':orig}
  for kind in ['fusion_r56','draft_r3']:sets['adapted_'+kind]=read_rows(parent/f'measurements/confirmation_{target}_full_{kind}')
  for tag,kind in [('adapted','fusion_r2'),('base','fusion_r2'),('base','fusion_r56'),('base','draft_r3')]:sets[tag+'_'+kind]=read_rows(R/f'measurements/mathfull_{target}_{tag}_{kind}')
  for name,rows in sets.items():
   t=sum(x['seconds'] for x in rows);out[name]={'request_seconds':t,'speedup_original':to/t,'speedup_AR':ta/t,'acceptance':1+sum(x['accepted_draft_tokens'] for x in rows)/sum(x['verification_iterations'] for x in rows),'tokens':sum(len(x['output_ids']) for x in rows)}
  result[target]=out
 put(R/'results/math.json',{'results':result,'controls':'reused matching parent128 timings; new models exact token audited','scope':'one seed; matched questions but target-generated continuations differ; follow-up reuses previously inspected confirmation set'})
 for target,rows in result.items():
  print(target)
  for name,row in rows.items():print(name,json.dumps(row))
if __name__=='__main__':main()
