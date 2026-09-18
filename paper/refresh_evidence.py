"""Explicit, scoped evidence refresh. Normal builds use frozen snapshots only."""
from pathlib import Path
import hashlib,json,re,shutil
P=Path(__file__).resolve().parent; R=P.parent
# Scope is explicit: adding a new report requires review rather than automatic import.
NAMES='''dflash_cross_size
2026-09-07_dflash_lora_pilot
2026-09-07_dflash_lora_objective
2026-09-07_dflash_lora_rank
2026-09-08_dflash_fusion_mechanism
2026-09-08_dflash_interface_architecture
2026-09-08_dflash_kicad_mapping
2026-09-08_dflash_lora_decisive_controls
2026-09-08_dflash_workload_transfer
2026-09-09_dflash_steering
2026-09-09_dflash_steering_causality
2026-09-09_dflash_nanocoder
2026-09-09_dflash_nanocoder_scaling
2026-09-09_dflash_nanocoder_dense
2026-09-09_dflash_nanocoder_diagnosis
2026-09-09_dflash_nanocoder_objectives
2026-09-10_dflash_nanocoder_direct
2026-09-10_dflash_auf_domains
2026-09-10_dflash_auf_scale
2026-09-10_dflash_kicad_auf_data_scale
2026-09-11_dflash_nanocoder_sampled_auf
2026-09-11_dflash_auf_mixture
2026-09-11_dflash_auf_target_router
2026-09-11_dflash_pooled_mixture
2026-09-11_dflash_pooled_target_router
2026-09-11_dflash_auf_mapper_probes'''.splitlines()
manifest=[]
def save(source,dest,data=None,selection=None):
 source=R/source; raw=source.read_bytes(); content=raw if data is None else data.encode()
 out=P/dest; out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(content)
 record={'path':str(source.relative_to(R)),'snapshot':dest,'sha256':hashlib.sha256(content).hexdigest(),'source_sha256':hashlib.sha256(raw).hexdigest()}
 if selection:record['selection']=selection
 manifest.append(record)
for f in (P/'data/reports').glob('*.md'): f.unlink()
for n in NAMES:save('experiment_logs/'+n+'.md','data/reports/'+n+'.md')
# Keep independently measured two-domain conditions, with no pooled multi-domain totals.
for stem,title,opening,rule in [
 ('2026-09-09_dflash_moe_deployment','Two-target fusion-expert routing','The independently trained Math/KiCad pair compares direct target-ID selection, a frozen-expert router, and jointly fitted experts plus router. It uses uniform block CE, 4,096 examples per domain, three epochs and 3,072 updates. This is serial alternating-target evaluation, not concurrent serving. Router-only fitting takes 801.6 seconds and inherits 816.7 seconds of two-GPU expert fitting; scratch takes 802.0 seconds without those expert fits. All 1,024 pair-study outputs match selected-target AR references.',lambda cells:cells[0].lower().startswith('pair')),
 ('2026-09-09_dflash_fusion_interpretability','Fusion steering on Math and KiCad','Paired fixed-prefix interventions use independently fitted Math/KiCad fusion-r56 experts. Reused uniform-CE training takes 179.8/636.9 seconds on two GPUs, respectively. These are offline prediction and geometry results on 32 prompts per domain, not live speed measurements. Methods define training-only mean calibration, target-shift projection and the two-domain cross-expert control.',lambda cells:cells[0].lower() in ['math','kicad'])]:
 raw=(R/'experiment_logs'/f'{stem}.md').read_text();ls=raw.splitlines();out=['# '+title,'',opening,''];i=0;section='Results'
 while i<len(ls):
  if ls[i].startswith('## '):section=ls[i][3:]
  if ls[i].startswith('|') and i+1<len(ls) and re.fullmatch(r'[| :\-]+',ls[i+1]):
   head=[c.strip() for c in ls[i].strip('|').split('|')]; i+=2;rows=[]
   while i<len(ls) and ls[i].startswith('|'):
    row=[c.strip() for c in ls[i].strip('|').split('|')]
    if rule(row):rows.append(row)
    i+=1
   if not rows:continue
   if head[0]=='Target':head=head[:3];rows=[r[:3] for r in rows]
   head=['Mean expert probabilities (math, KiCad)' if h.startswith('Mean expert probabilities') else h for h in head]
   out+=['## '+section,'','| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|']
   out+=['| '+' | '.join(row)+' |' for row in rows];out+=['']
  else:i+=1
 save('experiment_logs/'+stem+'.md','data/reports/'+stem+'.md','\n'.join(out),'Independent Math/KiCad conditions only; table cells unchanged, cross-expert table restricted to these two experts; no pooled allocation totals.')
# Snapshot required numerical records. Scoped geometry removes unused conditions and domains.
source='experiments/dflash_fusion_interpretability_20260909/results/summary.json'
mech=json.loads((R/source).read_text());mech=[r for r in mech if r['domain'] in ['math','kicad']]
for r in mech:
 r['conditions']={k:v for k,v in r['conditions'].items() if k in ['native','own','constant','perpendicular']}
save(source,'data/dflash_fusion_interpretability_20260909_summary.json',json.dumps(mech,indent=2),'Math/KiCad only; native, own, constant, perpendicular conditions.')
for family in ['dflash_steering_20260909','dflash_nanocoder_objectives_20260909','dflash_auf_scale_20260910','dflash_kicad_auf_data_scale_20260910','dflash_nanocoder_sampled_auf_20260911']:
 src='experiments/'+family+'/results/summary.json'
 if (R/src).exists():save(src,'data/'+family+'_summary.json')
for mode in ['oracle','learned']:
 save('experiments/dflash_auf_serving_20260911/results/'+mode+'.json','data/auf_serving_'+mode+'.json')
for mode in ['oracle','learned']:
 save('experiments/dflash_pooled_auf_20260911/results/'+mode+'.json','data/pooled_'+mode+'.json')
save('experiments/dflash_pooled_auf_20260911/validation/ar_postrun_audit.json','data/pooled_ar_audit.json')
save('experiments/dflash_auf_followup_20260911/results/probe_summary.json','data/auf_probe_summary.json')
# Remove obsolete snapshots from the current working evidence bank; archived sources remain intact.
keep={x['snapshot'] for x in manifest}|{'data/manifest.json'}
for f in (P/'data').glob('*.json'):
 if str(f.relative_to(P)) not in keep:f.unlink()
(P/'data/manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Frozen',len(manifest),'scoped evidence files.')
