from common import *
import numpy as np
# Node-local jobs publish only small results/metadata to shared project storage.
import os,shutil
shared=Path('/home')/os.environ['USER']/'spec_decode/experiments'/R.name
for category in ['measurements','modules']:
 if (shared/category).exists():shutil.copytree(shared/category,R/category,dirs_exist_ok=True)
old=json.loads((R.parent/'dflash_auf_followup_20260911/results/body_summary.json').read_text());results={}
lines=['# Body LoRA: DFlash decay CE versus AUF','', (R/'README.md').read_text() if (R/'README.md').exists() else 'Protocol: joint fusion-r56/alpha56 and body-r16/alpha32,5,447,680 parameters; exact existing4096 unique/domain,4096 response cap,8anchors,AUF,2000updates/16000presentations,seed42,AdamW1e-4,global batch8 on2L40S. Fixed final checkpoint. Frozen target LoRA, embedding, output head and norms. Reuse controls from completed body-AUF study.','', '| Target | Decay/native | Decay/AUF body | Decay/AUF mapper | Acceptance length | Fit minutes (2 GPUs) |','|---|---:|---:|---:|---:|---:|']
for d in ['math','kicad','nanocoder']:
 refs={x['group_id']:x for x in json.loads((R/'setup'/f'{d}_references.json').read_text())}
 chunks=[json.loads(p.read_text()) for p in (R/'measurements'/f'{d}_body').glob('*_part*.json')]
 assert len(chunks)==2 and all(x['complete'] for x in chunks)
 rows=[x for c in chunks for x in c['rows']];assert len(rows)==128 and len({x['group_id'] for x in rows})==128
 for x in rows:
  y=refs[x['group_id']];assert (x['output_ids'],x['finish_reason'])==(y['output_ids'],y['finish_reason'])
 train=json.loads((R/'modules'/d/'body_r16/summary.json').read_text());assert train['trainable_parameters']==4587520 and train['optimizer_steps']==2000
 sec=sum(x['seconds'] for x in rows);v=sum(x['verification_iterations'] for x in rows);a=sum(x['accepted_draft_tokens'] for x in rows)
 metrics={'seconds':sec,'tokens_per_second':sum(len(x['output_ids']) for x in rows)/sec,'acceptance_length':1+a/v,'draft_only_length':a/v,'training':train,'acceptance_survival':(np.sum([x['accepted_by_position'] for x in rows],axis=0)/v).tolist(),'controls':old['domains'][d]['metrics'],'speedups':{k:old['domains'][d]['metrics'][k]['seconds']/sec for k in ['native','mapper','body']}}
 results[d]=metrics;s=metrics['speedups'];lines.append(f"| {d} | {s['native']:.4f}x | {s['body']:.4f}x | {s['mapper']:.4f}x | {1+a/v:.4f} | {train['training_seconds']/60:.2f} |")
lines+=['','All384 decay outputs match selected-target references exactly. Control timings and their fitting costs are inherited, not fresh paired timings; body architecture, seed and initialization match AUF; only loss is changed. No mixed-serving or router inference in this experiment. Full per-request counters, fitted parameters, hashes, exact export audits and retained checkpoints are preserved.']
put(R/'results/summary.json',{'complete':True,'domains':results,'exact_requests':384,'control_timing':'inherited; same prompts/settings/model type'})
(R/'results/2026-09-11_dflash_body_decay.md').write_text('\n'.join(lines)+'\n')
