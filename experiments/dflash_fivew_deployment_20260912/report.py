"""Write a readable experiment log after each completed deployment mode."""
import argparse,json,statistics,os
from pathlib import Path
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--policy',choices=['oracle','learned'],required=True);a=p.parse_args()
selection=json.loads((R/'setup/selection.json').read_text());request=json.loads((R/'setup'/f'requests_{a.policy}_trial0.json').read_text());refs={(x['domain'],x['group_id']):x for x in request['full']};results={}
for mode in ['ar','native','mapped','body']:
 p=R/'measurements'/f'{os.environ.get("SD_TRIAL","optimized_trial0")}_full_{a.policy}_{mode}_c12.json'
 if not p.exists():continue
 d=json.loads(p.read_text());assert d['complete'] and d['jit_events_during_measurement']==0 and len(d['rows'])==384
 assert len({(x['domain'],x['group_id']) for x in d['rows']})==384
 exact=sum((x['output_ids'],x['finish_reason'])==(refs[x['domain'],x['group_id']]['reference_ids'],refs[x['domain'],x['group_id']]['reference_finish']) for x in d['rows'])
 before=d['before']['counts'];after=d['after']['counts'];n=after.get('num_drafts',0)-before.get('num_drafts',0);acc=after.get('num_accepted_tokens',0)-before.get('num_accepted_tokens',0)
 results[mode]={'exact_vs_old':exact,'seconds':d['elapsed_seconds'],'tokens_per_second':sum(len(x['output_ids']) for x in d['rows'])/d['elapsed_seconds'],'acceptance':1+acc/n if n else None,'latency_median':statistics.median(x['seconds'] for x in d['rows']),'fit_seconds':sum(selection['domains'][name][mode]['recipe']['fit_seconds'] for name in ['math','kicad','nanocoder']) if mode in ['mapped','body'] else 0}
accuracy=sum(x['domain']==x.get('source_domain',x['domain']) for x in request['full'])/384
lines=[f'# Five-W / body-r128 three-LoRA deployment — {a.policy}','',f'Status: {len(results)}/2 modes complete. Routing accuracy against source-domain labels: {accuracy:.4%}.','',
'One shared active-LoRA target and one shared native DFlash draft body; frozen resident banks selected with the target ID. Full five-W maps folded into full fusion matrices and applied by a custom token-grouped Triton kernel. Body uses custom rank128/alpha256 Punica integration in q/k/v/o/gate/up/down, fusion frozen. This is not an official multi-LoRA DFlash backend.12concurrent clients,384fixed requests,128/source domain; greedy nonthinking, caps2048/8192/2048. Canonical target verification retained. Raw warmup, malformed-input/kernel gates, source/input hashes and selected-target references remain in setup/validation/measurements.','',
'| Method | Tokens/s | Acceptance incl. bonus | Median latency s | Total inherited fit seconds |','|---|---:|---:|---:|---:|']
for mode,v in results.items():lines.append(f'| {mode} | {v["tokens_per_second"]:.3f} | {v["acceptance"]} | {v["latency_median"]:.4f} | {v["fit_seconds"]:.2f} |')
if 'mapped' in results and 'body' in results:lines+=['',f'Mapper/body throughput multiplier: {results["body"]["seconds"]/results["mapped"]["seconds"]:.5f}×.']
for mode,v in results.items():
 for base in ['ar','native']:
  if base in results:lines.append(f'{mode} vs {base}: {results[base]["seconds"]/v["seconds"]:.5f}×')
lines+=['','Exact agreement against previous reference outputs is recorded per mode; optimized kernels can produce numerical differences. Independent target-greedy auditing is required during gates. Throughput is on generated outputs, not a claim of identical-output latency reduction. Startup/warmup excluded; workload drain included. All TTFT/TPOT, memory and counter records are retained. AR/native multipliers use only fresh matching optimized controls. Compilation enabled, batch invariance disabled, async scheduling/CUDA graphs selected by pinned backend; resolved settings recorded. One timing pair does not establish measurement uncertainty.','', 'Exact selected checkpoint provenance and per-domain training recipes:', '```json',json.dumps(selection,indent=2),'```']
(R/'results').mkdir(exist_ok=True);(R/'results'/f'{a.policy}.json').write_text(json.dumps(results,indent=2));log=R.parents[1]/'experiment_logs'/f'2026-09-12_dflash_fivew_deployment_{a.policy}.md';log.parent.mkdir(exist_ok=True);log.write_text('\n'.join(lines)+'\n')
