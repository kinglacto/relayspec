from pathlib import Path
import json,csv,numpy as np
R=Path(__file__).resolve().parent
selection=json.loads((R/'setup/selection.json').read_text());router=json.loads((R/'results/router.json').read_text())
for policy in ['oracle','learned']:
 metrics=[];domains=[];ratios=[]
 for rep in range(2):
  refs=json.loads((R/'setup'/f'requests_{policy}_trial{rep}.json').read_text())['full'];pair={}
  for mode in ['native','mapped']:
   x=json.loads((R/'measurements'/f'trial{rep}_full_{policy}_{mode}_c12.json').read_text());assert x['complete'] and not x['disagreements'] and x['jit_events_during_measurement']==0 and len(x['rows'])==384
   assert x['after']['worker'][0]['device']=='NVIDIA L40S'
   for ref,row in zip(refs,x['rows']):assert (ref['domain'],ref['group_id'],ref['reference_ids'],ref['reference_finish'])==(row['selected_domain'],row['group_id'],row['output_ids'],row['finish_reason'])
   a=x['after']['counts'];b=x['before']['counts'];A=a['num_accepted_tokens']-b['num_accepted_tokens'];V=a['num_drafts']-b['num_drafts'];P=a['num_draft_tokens']-b['num_draft_tokens'];pos=np.array(a['num_accepted_tokens_per_pos'])-b['num_accepted_tokens_per_pos'];assert A==sum(pos)
   n=sum(len(y['output_ids']) for y in x['rows']);m={'repeat':rep,'mode':mode,'seconds':x['elapsed_seconds'],'tokens':n,'tokens_per_second':n/x['elapsed_seconds'],'tau':1+A/V,'accepted_proposed':A/P,'accepted':A,'proposed':P,'iterations':V,'survival':(pos/V).tolist(),'allocated_GiB':x['after']['worker'][0]['allocated_bytes']/2**30}
   for key in ['seconds','ttft_seconds','tpot_seconds','route_seconds','render_seconds']:
    for q in [.5,.95]:m[key+'_p'+str(int(q*100))]=float(np.quantile([y[key] for y in x['rows']],q))
   metrics.append(m);pair[mode]=m
   for d,name in enumerate(['math','kicad','nanocoder']):
    rr=[y for ref,y in zip(refs,x['rows']) if ref['source_domain']==d];domains.append({'repeat':rep,'mode':mode,'domain':name,'requests':len(rr),'summed_latency':sum(y['seconds'] for y in rr)})
  assert pair['native']['tokens']==pair['mapped']['tokens'];ratios.append({'repeat':rep,'speedup_vs_native':pair['mapped']['tokens_per_second']/pair['native']['tokens_per_second']})
 for d in domains:
  n=next(y for y in domains if y['repeat']==d['repeat'] and y['domain']==d['domain'] and y['mode']=='native');d['latency_speedup']=n['summed_latency']/d['summed_latency']
 out={'complete':True,'exact_requests':1536,'policy':policy,'comparisons':ratios,'metrics':metrics,'per_source_domain':domains,'selection':selection,'router':router,'limitations':'Per-domain latency ratios under contention,not isolated throughput; acceptance counters aggregate. Two paired repeats,not a population confidence interval. Router predicts source domain,not best-expert quality.'}
 (R/'results'/f'{policy}.json').write_text(json.dumps(out,indent=2)+'\n')
 with (R/'results'/f'{policy}_per_domain.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(domains[0]));w.writeheader();w.writerows(domains)
 title='Multi-LoRA mixture' if policy=='oracle' else 'Learned target-LoRA router'
 lines=['# '+title+' with matched sampled-AUF fusion mappers','',
 'One BF16 Qwen3-4B target and one frozen DFlash drafter; active GSM8K,KiCad,NanoCoder LoRAs. All mapper checkpoints are reused: fusion-r56,alpha56,4096 unique examples/domain,4096 response-token cap,8 sampled clean-anchor+15-mask blocks,2000 optimizer updates/16000 presentations. AUF loss L=sum(m*w*CE)/sum(m*w),detached strict-prefix correctness weights,first failure included. Native random-A/zero-B initialization,AdamW1e-4,betas(.9,.999),eps1e-8,wd0,clip1,100-step warmup/cosine to2000,seed42,globalbatch8 across2GPUs. Frozen draft body/norms/embed/head. Target feature layers[1,9,17,25,33],dense cache; sampled loss. Checkpoint paths/hashes and measured fitting costs in setup/selection.json. No mapper retraining in this deployment study.','',
 'Canonical vLLM AsyncLLM and LoRARequest/Punica kernels with the existing audited request-indexed fusion hook; rank padded to64,alpha/r=1,no bias. Target-ID selects the matching mapper for the entire request. Request batches preserve target/drafter token ordering and original verification. Native and mapped use identical active-target requests. Adapter-specific chat templates,thinking disabled,temperature0,top_p1,top_k disabled,seed0. Actual installed package/source hashes in setup/runtime_*.json. This is custom fusion integration,not an official upstream experiment.','',
 'Fixed128 prompts/domain,384 total; existing held-out evaluation data,math/NanoCoder cap2048,KiCad8192. Twelve closed-loop streaming clients; same order in each native/mapped pair. Two repetitions reverse condition order. L40S GPUs,one engine/GPU,max4 assistant GPUs. Exclude model loading/short warmup,retain bounded full-workload JIT warmup separately. Report throughput including workload drain,latency excluding client semaphore wait; include route/render overhead. Every1536 output sequences and finish reasons per policy match selected-target AR references.','',
 ('Clients supply their target adapter ID.' if policy=='oracle' else 'Prompt-only hard top1 router:4096 user-only examples/domain,word1/2gram TF-IDF(max32768,min_df2,sublinearTF,L2),multinomial logistic regression C1,lbfgs,max300,tol1e-6,seed42,float64. Fit locally,freeze before timing,verify canonical/export parity and malformed inputs. Router labels are source domain,not quality-optimal experts. Misroutes use AR references for the actually selected target. Router is fixed for each response; no token-level soft target mixing.'),'',
 '| Domain | Mapper training wall min (2 GPUs) |','|---|---:|']
 for z in selection['sources']:lines.append(f"| {z['domain']} | {z['training_seconds']/60:.2f} |")
 lines+=['',f"Router CPU fitting: {router['training_seconds_cpu']:.3f}s; held-out source-domain accuracy: {router['accuracy']:.3%}.",'','| Repeat | Speedup vs native | Native τ | Mapped τ |','|---|---:|---:|---:|']
 for z in ratios:
  mm={m['mode']:m for m in metrics if m['repeat']==z['repeat']};lines.append(f"| {z['repeat']} | {z['speedup_vs_native']:.4f}x | {mm['native']['tau']:.3f} | {mm['mapped']['tau']:.3f} |")
 lines+=['','τ=1+accepted draft tokens/verification steps. Full throughput,latency,TTFT,TPOT,memory,acceptance fraction/survival,router probabilities/confusion and per-source latency ratios in results/'+policy+'.json. Per-domain ratios are latency under contention; aggregate counters do not establish per-domain acceptance. Existing test sets have been used in prior model selection; these results are exploratory and two repeats do not quantify seed or workload-population uncertainty.']
 name='2026-09-11_dflash_auf_'+('mixture' if policy=='oracle' else 'target_router')+'.md';(R.parents[1]/'experiment_logs'/name).write_text('\n'.join(lines)+'\n');(R/'results'/name).write_text('\n'.join(lines)+'\n')
(R/'results/COMPLETE.json').write_text(json.dumps({'complete':True,'exact_requests':3072,'policies':['oracle','learned']},indent=2)+'\n')
