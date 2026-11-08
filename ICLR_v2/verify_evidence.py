"""Check paper arithmetic, frozen headline values, provenance and PDF references.

This verifies recorded observations and manuscript transcription, not new experiments.
"""
from pathlib import Path
import hashlib, json, re, statistics, subprocess
P=Path(__file__).resolve().parent; R=P.parent
checks=[]
def check(ok, message):
    if not ok: raise AssertionError(message)
    checks.append(message)
def number(x):
    return float(re.search(r'[-+]?\d+(?:\.\d+)?',x).group())
def rows(path,n):
    result=[]
    for line in path.read_text().splitlines():
        c=[x.strip() for x in line.split('&')]
        if len(c)==n and re.match(r'^[-+]?\d',c[2]):result.append(c)
    return result
def close(a,b,tol=.0051): return abs(a-b)<=tol
E=json.loads((R/'paper/data/sweep/evidence.json').read_text())
D=json.loads((P/'audit/table_data.json').read_text())
for path,h in json.loads((P/'audit/source_hashes.json').read_text()).items():
    check(hashlib.sha256((R/path).read_bytes()).hexdigest()==h, 'Source hash: '+path)
for path,h in json.loads((P/'audit/expansion_hashes.json').read_text()).items():
    check(hashlib.sha256((R/path).read_bytes()).hexdigest()==h, 'Expansion source hash: '+path)
# Table 1: three-fit means recomputed independently from the saved pass records.
X=R/'experiments/paper_expansion_20260919/results'
def J(rel): return json.loads((X/rel).read_text())
def pm_cells(c):
    m=re.match(r'([-+]?\d+\.\d+)\{\\scriptsize\$\\pm\$\.(\d+)\}',c.strip())
    return float(m.group(1)), float('0.'+m.group(2))
t1=[[x.strip() for x in l.split('&')] for l in (P/'generated/table1_rows.tex').read_text().splitlines() if l.count('&')==8]
check(len(t1)==17,'All 17 Table 1 workload rows present')
check((P/'audit/table1_original.tex').exists(),'Original single-fit Table 1 retained for provenance')
greedy={r['label']:r for r in J('completed_three_checkpoint_means.json')['rows']}
sampled={(c['size'],c['domain']):c for c in J('sampled_three_checkpoint_means.json')['complete_cases']}
cross={(c['pair'],c['task'],c['temperature']):c for c in J('cross_checkpoint_progress.json')['complete_cases']}
rr=json.loads((R/'experiments/dflash_transformers_20260912/results/rerun_table.json').read_text())
ar={('4b',z['domain']):z['tokens_per_second'] for z in rr if z['method']=='ar'}
ar.update({('8b',z['domain']):z['mean_rollout_tps'] for z in E['eight_standalone'] if z['method']=='ar'})
ar[('4b','kicad')]=J('kicad_ar2048_reference.json')['ar']['mean_request_tps']
for row,(label,size,dom) in zip(t1[:5],[('4B + GSM8K LoRA','4b','math'),('4B + KiCad LoRA','4b','kicad'),('4B + NanoCoder LoRA','4b','nanocoder'),('8B + math LoRA','8b','math'),('8B + CodeAlpaca LoRA','8b','codealpaca')]):
    g=greedy[label];n=g['native_mean_tps']
    per=[t/n for t in g['per_checkpoint_tps']]
    check(len(per)==3,'Three fits: '+label)
    m=statistics.mean(per);v,sdv=pm_cells(row[7])
    check(close(v,m) and close(sdv,statistics.stdev(per),.0051),'Table 1 T=0 ratio/SD: '+label)
    check(close(number(row[2]),ar[(size,dom)]) and close(number(row[3]),statistics.mean(g['per_checkpoint_tps'])/ar[(size,dom)]) and close(number(row[5]),n/ar[(size,dom)]),'Table 1 AR speedups: '+label)
    check(close(number(row[4]),statistics.mean(g['per_checkpoint_acceptance'])),'Table 1 acceptance: '+label)
    s_=sampled[(size,dom)];ns=s_['native']['mean_request_tps'];ps=[c['mean_request_tps']/ns for c in s_['checkpoints']]
    v,sdv=pm_cells(row[8]);check(len(ps)==3 and close(v,statistics.mean(ps)) and close(sdv,statistics.stdev(ps),.0051),'Table 1 T=1 ratio/SD: '+label)
tar={}
for l in (R/'paper/phase2/generated/transfer_main.tex').read_text().splitlines():
    c=[x.strip() for x in l.split('&')]
    if len(c)==9 and c[0] in ('T1','T2','T4'): tar[(c[0],c[1])]=float(c[2])
for row,(pair,task) in zip(t1[5:],[(p_,t_) for p_ in ['T1','T2','T4'] for t_ in ['math','gsm','code','chat']]):
    for temp,col in [(0,7),(1,8)]:
        c=cross[(pair,task,temp)];n=statistics.mean(q['mean_request_tps'] for q in c['native']['passes'])
        check(len(c['native']['passes'])==3 and len(c['checkpoints'])==3,f'Complete groups: {pair}/{task}/T{temp}')
        per=[statistics.mean(q['mean_request_tps'] for q in k['passes'])/n for k in c['checkpoints']]
        v,sdv=pm_cells(row[col].replace('$^\\dagger$',''))
        check(close(v,statistics.mean(per)) and close(sdv,statistics.stdev(per),.0051),f'Table 1 cross ratio/SD: {pair}/{task}/T{temp}')
    c=cross[(pair,task,0)];n=statistics.mean(q['mean_request_tps'] for q in c['native']['passes'])
    mt=statistics.mean(statistics.mean(q['mean_request_tps'] for q in k['passes']) for k in c['checkpoints'])
    check(close(number(row[2]),tar[(pair,task)]) and close(number(row[3]),mt/tar[(pair,task)]) and close(number(row[5]),n/tar[(pair,task)]),f'Table 1 cross AR speedups: {pair}/{task}')
# Table 3: placement repeats from the per-run records.
prow={l.split('&')[0].strip():l.split('&') for l in (P/'generated/placement_rows.tex').read_text().splitlines() if '&' in l}
for label,arch in [('Five per-stream maps','maps_full'),('Fused projection update','fusion_delta'),('Drafter-transformer LoRA','body_r128'),('Joint map over all streams','joint_auf'),('Rank-128 whole maps','maps_r128')]:
    means=[]
    for d,cell in zip(['math','kicad','nanocoder'],prow[label][2:5]):
        z=[r['speedup_vs_native'] for r in J(f'{d}_architecture_greedy.json')['rows'] if r['run_id'] in (f'4b_{d}_subset43_{arch}',f'4b_{d}_subset44_{arch}')]
        check(len(z)==2,f'Two fresh subsets: {arch}/{d}');means.append(statistics.mean(z))
        shown=float(re.sub(r'\\textbf\{|\\underline\{','',cell).strip().replace('$-$','-').split('{')[0])
        check(close(shown,100*(means[-1]-1),.051),f'Placement gain: {arch}/{d}')
    check(close(number(re.sub(r'\\textbf\{|\\underline\{','',prow[label][5])),statistics.harmonic_mean(means),.0006),'Placement harmonic mean: '+arch)
# In-domain table: recompute from the matched-domain summaries.
drows=[[x.strip().rstrip('\\').strip() for x in l.split('&')] for l in (P/'generated/domain_rows.tex').read_text().splitlines() if '&' in l]
# DFlash-layout main tables: every cell equals the verified Table 1 / in-domain rows above.
def cells(name):
    out=[]
    for l in (P/f'generated/{name}_rows.tex').read_text().splitlines():
        if '&' in l and 'Temperature' not in l:
            c=[re.sub(r'\\textbf\{|\\underline\{|\}|\$\\times\$|\$\^\\dagger\$','',x).strip().rstrip('\\').strip() for x in l.split('&')]
            out.append(c)
    return out
L=cells('lora')
check([r[0] for r in L]==['DFlash','RelaySpec','\\quad{\\scriptsize\\emph{vs.\\ DFlash']*2,'LoRA table rows')
_ar={x['label']:x for x in json.loads((R/'experiments/ar_t1_lora_20260926/summary.json').read_text())}
_lab=['Qwen3-4B + GSM8K LoRA','Qwen3-4B + KiCad LoRA','Qwen3-4B + NanoCoder LoRA','Qwen3-8B + GSM8K LoRA','Qwen3-8B + CodeAlpaca LoRA']
_em=lambda c: float(re.sub(r'\{|\\scriptsize|\\emph','',c))
for j,row in enumerate(t1[:5]):
    ar_,ref_ar,map_ar,rs,rs_tau,ref_tau=number(row[2]),number(row[5]),number(row[3]),pm_cells(row[7])[0],number(row[4]),number(row[6])
    check(close(float(L[0][1+2*j]),ref_ar,.0051) and close(float(L[1][1+2*j]),map_ar,.0051) and close(_em(L[2][1+2*j]),rs,.0051),f'LoRA table T=0 speedups: target {j}')
    check(close(float(L[0][2+2*j]),ref_tau,.0051) and close(float(L[1][2+2*j]),rs_tau,.0051),f'LoRA table T=0 tau: target {j}')
    c=_ar[_lab[j]]; check(c['status']=='complete','T=1 AR audited: '+_lab[j])
    check(close(float(L[3][1+2*j]),c['unadapted_over_ar'],.0051) and close(_em(L[5][1+2*j]),pm_cells(row[8])[0],.0051),f'LoRA table T=1 speedups: target {j}')
    check(close(float(L[4][1+2*j]),c['relayspec_over_ar'],.0151),f'LoRA table T=1 RelaySpec over AR: target {j}')
check(close(_em(L[2][11]),statistics.mean(pm_cells(r[7])[0] for r in t1[:5]),.0051) and close(_em(L[5][11]),statistics.mean(pm_cells(r[8])[0] for r in t1[:5]),.0051),'LoRA table averages')
rowof={(p_,t_):r for r,(p_,t_) in zip(t1[5:],[(p_,t_) for p_ in ['T1','T2','T4'] for t_ in ['math','gsm','code','chat']])}
SDm,CDm=cells('samedomain'),cells('crossdomain')  # same dataset: Chat, CodeAlpaca | cross dataset: MATH, GSM8K, LCB ; cross domain: LCB, Chat, CodeAlpaca
check(all(len(r)==11 for r in SDm) and all(len(r)==7 for r in CDm),'Same/cross-domain table shapes')
for i,p_ in enumerate(['T1','T2','T4']):
    for tab,t_,col in [(SDm,'math',5),(SDm,'gsm',7),(CDm,'code',1),(CDm,'chat',3)]:
        check(close(float(tab[i][col]),pm_cells(rowof[(p_,t_)][7])[0],.0051) and close(float(tab[i][col+1]),number(rowof[(p_,t_)][4]),.0051),f'Transfer tables T=0: {p_}/{t_}')
        if len(tab)==6: check(close(float(tab[3+i][col]),pm_cells(rowof[(p_,t_)][8].replace('$^\\dagger$',''))[0],.0051),f'Transfer tables T=1: {p_}/{t_}')
    d=drows[i]
    check(close(float(SDm[i][1]),pm_cells(d[2])[0],.0006) and close(float(SDm[i][3]),pm_cells(d[5])[0],.0006) and close(float(SDm[i][9]),pm_cells(d[8])[0],.0006),f'Same-domain fits: {p_}')
    check(close(float(CDm[i][5]),pm_cells(d[4])[0],.0006),f'Cross-domain CodeAlpaca math fit: {p_}')
_T1D=R/'experiments/temp1_domain_pairing_20260925/summary.json'
if _T1D.exists():  # temperature-1 in-domain / paired-code cells equal the audited package summary
    _g={(g['pair'],g['cohort'],g['family']):g for g in json.loads(_T1D.read_text())['groups']}
    for i,p_ in enumerate(['T1','T2','T4']):
        for tab,col,key in [(SDm,1,'chat/indomain'),(SDm,3,'codealpaca/indomain'),(SDm,9,'lcb/codefit'),(CDm,5,'codealpaca/numina')]:
            g=_g[(p_,)+tuple(key.split('/'))]; shown=tab[3+i][col] if len(tab)==6 else None
            if g['n_fits_used']==3: check(shown is not None and close(float(shown),g['ratio_mean'],.0006) and close(float(tab[3+i][col+1]),g['acceptance_mean'],.0051),f'T=1 transfer cell: {p_}/{key}')
            else: check(shown in (None,'--'),f'T=1 transfer cell pending: {p_}/{key}')
XT=json.loads((P/'audit/expansion_data.json').read_text())
check(XT['lora_table']['sd_t0']<=.04+1e-9 and XT['lora_table']['sd_t1']<=.06+1e-9,'LoRA caption SD bounds')
check(XT['cross_tables']['same_domain_sd']<=.05 and XT['cross_tables']['cross_domain_sd']<=.04,'Transfer caption SD bounds')
rob=json.loads((R/'experiments/dflash_matched_domain_20260922/results/robustness_summary.json').read_text())['checkpoints']
rob24=json.loads((R/'experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/results/robustness_summary.json').read_text())['checkpoints']
check(all(len([z for z in rob24 if z['pair']==p_ and z['domain']==d_ and z['complete']])==3 for p_ in ['T2','T4'] for d_ in ['chat','codealpaca']),'T2/T4 in-domain: three complete fits each')
m24={(r['pair'],r['domain']):r for r in json.loads((R/'experiments/dflash_matched_domain_t2_t4_20260923/results/summary.json').read_text())['results']}
cfr={(r['pair'],r['domain']):r for r in json.loads((R/'experiments/dflash_matched_domain_closed_form_20260924/results/partial_summary.json').read_text())['results']}
nat={('T1','chat'):statistics.mean(q['mean_request_tps'] for q in cross[('T1','chat',0)]['native']['passes'])}
ev=json.loads((R/'experiments/dflash_matched_domain_20260922/evaluations/1b103b6b172223515869ffe50deba9ef4fa0fd923c3743e1744828cf44190044/part0.json').read_text())
check(ev['contract']['method']=='native' and ev['contract']['domain']=='codealpaca' and len(ev['rows'])==128,'T1 CodeAlpaca native control identity')
nat[('T1','codealpaca')]=statistics.mean(len(r['output_ids'])/r['seconds'] for r in ev['rows'])
for k,r in m24.items(): nat[k]=r['native_request_tps']
nat[('T2','chat')]=statistics.mean(q['mean_request_tps'] for q in cross[('T2','chat',0)]['native']['passes'][1:])
check(abs(nat[('T2','chat')]-104.03)<.01,'T2 Chat native uses the two new-boundary passes')
# P1 raw outputs: fresh three-pass CodeAlpaca native, NuminaMath fits on CodeAlpaca, code fits on LiveCodeBench.
import glob as _g
def _tps(rows): return statistics.mean(len(r['output_ids'])/r['seconds'] for r in rows)
P1RAW=R/'experiments/p1_code_pairing_20260925/full_raw'; P1C=json.loads((R/'experiments/p1_code_pairing_20260925/cells.json').read_text())
_ca,_lcb={},{}
for f in _g.glob(str(P1RAW/'**/*.json'),recursive=True):
    j=json.loads(Path(f).read_text());c=j['contract']
    if j.get('preflight') or len(j['rows'])!=128: continue
    if c.get('domain')=='codealpaca': _ca.setdefault((c['pair'],c.get('checkpoint') or 'native'),[]).append(_tps(j['rows']))
    elif 'case' in c and c.get('profile_bridge') is False and c['case'].get('eval','').endswith('code_confirmation.json') and c['method']=='mapped': _lcb.setdefault(c['case']['pair'],{}).setdefault(c['checkpoint_sha'],[]).append(_tps(j['rows']))
for p_ in ['T1','T2','T4']:
    check(len(_ca[(p_,'native')])==3 and all(len(_ca[(p_,ck)])==3 for ck in P1C['codealpaca_numina_checkpoints'][p_].values()),f'P1 three passes: CodeAlpaca {p_}')
    check(len(_lcb[p_])==3 and all(len(v)==3 for v in _lcb[p_].values()),f'P1 three fits x three passes: LiveCodeBench {p_}')
    nat[(p_,'codealpaca')]=statistics.mean(_ca[(p_,'native')])
for row,pair in zip(drows,['T1','T2','T4']):
    num=[statistics.mean(_ca[(pair,ck)])/nat[(pair,'codealpaca')] for ck in P1C['codealpaca_numina_checkpoints'][pair].values()]
    check(close(float(row[4].split('{')[0]),statistics.mean(num),.0006),f'P1 NuminaMath fit on CodeAlpaca: {pair}')
    lnat=statistics.mean(q['mean_request_tps'] for q in cross[(pair,'code',0)]['native']['passes'])
    lr=[statistics.mean(v)/lnat for v in _lcb[pair].values()]
    check(close(float(row[8].split('{')[0]),statistics.mean(lr),.0006),f'P1 code fit on LiveCodeBench: {pair}')
    check(close(float(row[7]),cross[(pair,'code',0)]['mean_speedup_vs_native'],.0006),f'LiveCodeBench math-fit column: {pair}')
for row,pair in zip(drows,['T1','T2','T4']):
    mf=cross[(pair,'chat',0)]['mean_speedup_vs_native'];check(close(float(row[1]),mf,.0006),f'In-domain table NuminaMath Chat: {pair}')
    for d,ci,cc in [('chat',2,3),('codealpaca',5,6)]:
        fit=statistics.mean(z['mean_request_tps_mean'] for z in rob if z['domain']==d) if pair=='T1' else statistics.mean(z['mean_request_tps_mean'] for z in rob24 if z['pair']==pair and z['domain']==d)
        check(close(float(row[ci].split('{')[0]),fit/nat[(pair,d)],.0006),f'In-domain fit ratio: {pair}/{d}')
        check(close(float(row[cc]),cfr[(pair,d)]['request_tps_mean']/nat[(pair,d)],.0006),f'Closed-form ratio: {pair}/{d}')
ret=[r['retained_percent']['request_tps'] for r in cfr.values()];acc=[r['retained_percent']['acceptance'] for r in cfr.values()]
check(len(ret)==6 and close(min(ret),97.0,.05) and close(max(ret),99.6,.05) and close(min(acc),97.4,.05) and close(max(acc),99.4,.05),'Closed-form retained ranges quoted in text')
text_main=''.join((P/'sections'/f).read_text() for f in ['abstract.tex','experiments.tex','conclusion.tex','introduction.tex'])
_XD=json.loads((P/'audit/expansion_data.json').read_text());_t1c={(r['pair'],r['task']):r['ratio'] for r in _XD['table1'] if r['kind']=='cross'};_dm=_XD['domain']
_ret={p_:[_t1c[(p_,'code')]/_dm[f'{p_}/codealpaca']['lcb_codefit_ratio'],_t1c[(p_,'chat')]/_dm[f'{p_}/chat']['fit_ratio'],_dm[f'{p_}/codealpaca']['numina_ca_ratio']/_dm[f'{p_}/codealpaca']['fit_ratio']] for p_ in ['T1','T2','T4']}
_q=_ret['T1']+_ret['T2']
check(f"{100*_t1c[('T1','code')]:.1f}"=='83.9' and f"{100*_t1c[('T1','chat')]:.1f}"=='89.7' and round(100*min(_ret['T4']))==67 and round(100*max(_ret['T4']))==79,'Section 4.3 retention percentages')
for phrase in ['1.05$\\times$','2.09$\\times$','1.04--1.72$\\times$','83.9\\% and 89.7\\%','67--79\\%']:
    check(phrase in text_main,'Quoted main-text number present: '+phrase)
# Abstract (authors' submitted text with approved number updates): every quoted number is present and traced below.
abs_t=(P/'sections/abstract.tex').read_text()
_sdr=[l for l in (P/'generated/samedomain_rows.tex').read_text().split('Temperature = 1')[0].splitlines() if 'leftarrow' in l]
_xn=lambda k:[float(re.sub(r'[^0-9.]','',c)) for c in [x for x in _sdr if x.startswith(k)][0].split('&')[1::2]]
_t1,_t2=_xn('Qwen3-8B $\\leftarrow$ Qwen3-4B'),_xn('Qwen3-4B $\\leftarrow$ Qwen3-8B')
import decimal as _dc
_pc=lambda x:str((_dc.Decimal(str(x))*100).quantize(_dc.Decimal('1'),rounding=_dc.ROUND_HALF_UP))
check(f'{_pc(min(_t1))}--{_pc(max(_t1))}'=='94--100' and f'{_pc(min(_t2))}--{_pc(max(_t2))}'=='88--97','Abstract: T1 94-100% and T2 88-97% of native match the printed Table 2 values (temperature 0, half-up)')
for phrase in ['53\\% on average over the unadapted drafter','94--100\\% of native-drafter throughput across math, code, and chat','reaches 88--97\\%.','77\\% higher','up to 105\\%']:
    check(phrase in abs_t,'Abstract number present: '+phrase)
lo=[statistics.mean(greedy[l]['per_checkpoint_tps'])/greedy[l]['native_mean_tps'] for l in greedy]
check(close(100*(min(lo)-1),4.84,.01) and close(100*(max(lo)-1),108.84,.01),'Abstract: up to 109% LoRA gain (max of Table 1 LoRA ratios)')
_q4=[r for r in json.loads((P/'audit/expansion_data.json').read_text())['table1'] if r['kind']=='lora' and r['target'].startswith('Qwen3-4B')]
check([r['workload'] for r in _q4]==['GSM8K','KiCad','NanoCoder'] and round(100*(statistics.mean(r['ratio'] for r in _q4)-1))==53,'Abstract: mean Qwen3-4B LoRA gain is 53% (Table 2)')
P1S=json.loads((P/'audit/sources/p1_summary.json').read_text())
check(round(100*P1S['T1']['lcb_indomain']['ratio'],1)==96.4,'Abstract: 96.4% = T1 code fit on LiveCodeBench')
EGD=json.loads((P/'audit/eagle_data.json').read_text())
check(round(100*(max(v['ratio'] for v in EGD.values())-1))==105,'Abstract: up to 105% EAGLE-3 gain (three timing passes)')
check(round(100*4324/2440-100)==77,'Abstract: 77% serving gain')
hi=[statistics.mean(c['mean_request_tps'] for c in sampled[k]['checkpoints'])/sampled[k]['native']['mean_request_tps'] for k in sampled]
check(close(100*(min(hi)-1),3.62,.01) and close(100*(max(hi)-1),71.59,.01),'Abstract 4--72% sampled range')
# Cost table: recompute from the cited logs and sweep records.
for path,h in json.loads((P/'audit/cost_hashes.json').read_text()).items():
    check(hashlib.sha256((R/path).read_bytes()).hexdigest()==h,'Cost source hash: '+path)
C=json.loads((P/'audit/cost_data.json').read_text())
check(close(C['t1']['generation'],(6015+6096)/3600,.001) and close(C['t1']['features'],(3299.02+753.41)/3600,.001),'T1 generation/capture from cross-size log')
check(close(C['kicad']['generation'],1.9925,.0001) and close(C['kicad']['features'],0.6333,.0001),'KiCad generation/capture from KiCad log')
r32=[z['training_gpu_hours'] for z in E['scaling'] if z['domain']=='math' and z['architecture']=='body' and z['loss']=='AUF' and z['anchors']==32 and z['examples']==4096]
check(len(r32)==1 and close(C['native']['train_lo'],800000*6*r32[0]/4096,.01),'Native training lower bound uses measured 32-anchor rate')
check(close(C['native']['generation'],800000*(6015+6096)/16384/3600,.01),'Native generation at measured Qwen3-8B rate')
ctext=(P/'generated/cost_rows.tex').read_text();etext=(P/'sections/experiments.tex').read_text()
check(f"{C['t1']['total']:.2f}" in ctext and f"{C['kicad']['total']:.2f}" in ctext and 'Native' not in ctext and 'textbf' not in ctext and 'underline' not in ctext,'Cost rows match computed totals (RelaySpec rows only, unstyled)')
check(round(C['t1']['total'],1)==5.0 and round(C['t1']['fit'],2)==0.55 and round(C['native']['total_lo'])==271 and round(C['ratio_lo'])==54 and round(C['native']['total_hi'],-2)==1600,'Cost numbers quoted in text')
_E=json.loads((P/'audit/expansion_data.json').read_text())['e2_fits']
_lm=statistics.mean(float(r[2]) for r in _E if not r[0].startswith('T'));_cm=statistics.mean(float(r[2]) for r in _E if r[0].startswith('T'))
_lg=statistics.mean(float(r[3]) for r in _E if not r[0].startswith('T'));_cg=statistics.mean(float(r[3]) for r in _E if r[0].startswith('T'))
_SL={(r[0],int(r[3])):(float(r[5]),float(r[7])) for r in D['scalinglora']['rows'] if r[1]=='maps' and int(r[2])==4096}
_th=[_SL[(d,128)][0]/_SL[(d,32)][0]-1 for d in ['math','kicad','nanocoder']];_ti=[_SL[(d,128)][1]/_SL[(d,32)][1] for d in ['math','kicad','nanocoder']]
_SC={(int(r[0]),int(r[1]),r[2]):(float(r[5]),float(r[7])) for r in D['scalingcross']['rows']}
_dv=[v/_SC[(n,25,t)][0]-1 for (n,c,t),(v,fm) in _SC.items() if c!=25];_dt=[fm/_SC[(n,25,t)][1] for (n,c,t),(v,fm) in _SC.items() if c!=25]
check(f'{_lm:.1f}'=='4.6' and f'{_cm:.1f}'=='18.0' and f'{_lg:.2f}'=='0.15' and f'{_cg:.2f}'=='0.60','Section 4.5: mean fit times')
check(f'{100*min(_th):.1f}--{100*max(_th):.1f}'=='4.3--6.7' and f'{min(_ti):.1f}--{max(_ti):.1f}'=='2.5--3.5' and f'{100*min(_dv):.1f}'=='-3.7' and f'{100*max(_dv):.1f}'=='2.2' and f'{min(_dt):.1f}--{max(_dt):.1f}'=='1.5--4.7','Section 4.5: anchor and coverage trade-offs')
check('4.6 minutes on average on two L40S GPUs' in etext and '18.0 minutes' in etext and '4.3--6.7' in etext ,'Section 4.5: numbers quoted in text')
check(not any('54$\\times$' in (P/'sections'/f).read_text() for f in ['abstract.tex','introduction.tex','experiments.tex','conclusion.tex']),'No 54x claim in the main text')
placement=(P/'sections/objectives_table.tex').read_text()
# Objective table and EAGLE rows have distinct baseline families.
for label,source in [('Reconstruction, MSE100','Five-W — MSE100'),('Reconstruction, MSE50','Five-W — MSE50'),('Decaying cross-entropy','Five-W — decay CE'),('Accept-until-fail','Five-W — AUF')]:
    line=next(l for l in placement.splitlines() if l.startswith(label+' &') and len(l.split('&'))==6)
    ratios=[float(next(r[3] for r in D['crossarch']['rows'] if r[0]==source and r[1]==task)) for task in ['math','gsm','code','chat']]
    check(all(close(number(v),x,.0006) for v,x in zip(line.split('&')[1:],ratios+[statistics.harmonic_mean(ratios)])), 'Cross-objective ratios and HM: '+source)
for label,loss in [('Accept-until-fail','AUF'),('Decaying cross-entropy','Decay'),('Reconstruction, MSE50',None)]:
    line=next(l for l in placement.splitlines() if l.startswith(label+' &') and len(l.split('&'))==5)
    if loss is None:
        ratios=[float(next(r[3] for r in D['loramse']['rows'] if r[0]==d and r[1]=='50%')) for d in ['math','kicad','nanocoder']]
    else:
        ratios=[1+next(r['gain'] for r in E['ablation'] if r['domain']==d and r['loss']==loss and r['arch']=='maps_full')/100 for d in ['math','kicad','nanocoder']]
    check(all(close(number(v),x,.0006) for v,x in zip(line.split('&')[1:],ratios+[statistics.harmonic_mean(ratios)])), 'LoRA-objective ratios and HM: '+label)
for path,h in json.loads((P/'audit/eagle_hashes.json').read_text()).items():
    check(hashlib.sha256((R/path).read_bytes()).hexdigest()==h,'EAGLE pass source hash: '+path)
ES=json.loads((P/'audit/eagle_hashes.json').read_text()) and json.loads((R/'ICLR_v2/audit/sources/eagle_seed42_summary.json').read_text())
for domain,d in [('GSM8K','math'),('NanoCoder','nanocoder'),('KiCad','kicad')]:
    r=next(r for r in D['eagle1']['rows'] if r[0]==domain); s=ES[d]
    check(len(s['passes'])==3 and all(x['outputs_equal_pass0']==128 for x in s['passes']) and abs(s['passes'][0]['request_tps']-float(r[3]))<0.006,'EAGLE: three passes, identical outputs, pass 0 equals saved fit: '+domain)
    line=next(l for l in (P/'generated/eagle_rows.tex').read_text().splitlines() if '&'+domain+'&' in l)
    exp=[float(r[2]),s['request_tps_mean'],s['request_tps_mean']/float(r[2]),float(r[4]),s['tau_mean']]
    check(all(close(number(v),x) for v,x in zip(line.split('&')[2:],exp)),'EAGLE table from three passes: '+domain)
et2=(P/'sections/experiments.tex').read_text()
_er=[float(l.split('&')[4]) for l in (P/'generated/eagle_rows.tex').read_text().splitlines() if l.count('&')>=4]
check('1.47--2.05$\\times$' in et2 and f'{min(_er):.2f}'=='1.47' and f'{max(_er):.2f}'=='2.05','EAGLE: three-pass ratio range quoted in Section 4.8')
for label,mode in [('Unadapted $z_0$','native'),('Full RelaySpec','full'),('Parallel correction','radial'),('Perpendicular','perpendicular')]:
    line=next(l for l in (P/'sections/analysis_table.tex').read_text().splitlines() if l.startswith(label+'&'))
    values=[float(next(r[4] for r in D['direction']['rows'] if r[0]==d and r[1]==mode)) for d in ['GSM8K','NanoCoder']]
    check(all(close(number(v),x,.0006) for v,x in zip(line.split('&')[1:],values)), 'Matched dynamic direction control: '+mode)

# Section 4.9 serving numbers, from the saved client records (the dense-serving table was removed by the authors).
_sv={m:[z for z in E['serving'] if z['size']=='qwen4b' and z['policy']=='oracle' and z['concurrency']==32 and z['method']==m] for m in ['ar','native','mapped']}
_agg={m:v2[0]['aggregate_serving_tps'] for m,v2 in _sv.items()}
check(all(len(v2)==1 for v2 in _sv.values()) and round(_agg['mapped'])==4324 and f"{_agg['mapped']/_agg['native']:.2f}"=='1.77' and f"{_agg['mapped']/_agg['ar']:.1f}"=='5.2' and '4,324 tokens/s, 1.77$\\times$ that of the unadapted drafter and 5.2$\\times$ that of AR' in (P/'sections/experiments.tex').read_text(),'Serving: Section 4.9 numbers match saved client records')
# Ensure all main tables/figures point readers to the detailed appendix.
mainnames=['introduction','method','main_table','same_domain_table','cross_domain_table','specbench_table','sd2_main','experiments','analysis']
caption_count=0
for name in mainnames:
    tex=(P/'sections'/f'{name}.tex').read_text()
    for m in re.finditer(r'\\caption\{',tex):
        start=m.end();depth=1;i=start
        while depth:
            if tex[i]=='{':depth+=1
            elif tex[i]=='}':depth-=1
            i+=1
        caption=tex[start:i-1];caption_count+=1
        check(bool(re.search(r'\\ref\{app:',caption)), 'Appendix link in '+name+' caption')
_rel=(P/'sections/related.tex').read_text()
_f2=_rel[_rel.index('\\label{fig:headline}')-600:_rel.index('\\label{fig:headline}')]
check('\\ref{app:' in _f2[_f2.rindex('\\caption{'):],'Appendix link in Figure 2 caption (now placed after Table 1)')
# SD^2 comparison: recompute from the partner's seed-wise tables.
for path,h in json.loads((P/'audit/sd2_hashes.json').read_text()).items():
    check(hashlib.sha256((R/path).read_bytes()).hexdigest()==h,'SD2 source hash: '+path)
S2=json.loads((P/'audit/sd2_data.json').read_text())
check(all(len(v)==3 for d in S2['seed'].values() for v in d.values()),'SD2: three seeds per method and task')
check(all(S2['seed'][d]['relayspec'][k]>max(S2['seed'][d]['sd2_kl'][k],S2['seed'][d]['sd2_full'][k]) for d in S2['seed'] for k in range(3)),'SD2: RelaySpec best on every task and seed, including drafter fine-tuning')
check(all(S2['means'][f'{d}/sd2_full']>S2['means'][f'{d}/sd2_kl'] for d in S2['seed']),'SD2: drafter fine-tuning improves SD2 KL on every task')
check(round(S2['hm']['relayspec'],3)==1.406 and round(S2['hm']['sd2_full'],3)==1.332 and round(S2['hm']['sd2_kl'],3)==1.250 and 'sd2_auf' not in S2['hm'],'SD2: HM values quoted in text')
et=(P/'sections/experiments.tex').read_text()
_at=(P/'sections/additional_results.tex').read_text()
check('3.6--10.2\\% faster than SD$^2$ (HM 1.406 against 1.332) and 9.9--20.8\\% faster' in _at and '19$\\times$ fewer parameters' in _at and '\\input{generated/x_sd2cost}' not in _at,'SD2: text numbers present (Appendix A.1); cost table removed by the authors')
check(round(S2['hm']['omnidraft'],3)==1.225 and all(S2['means'][f'{d}/relayspec']>S2['means'][f'{d}/omnidraft'] for d in S2['seed']) and '(HM 1.225,' in _at and '2.124 against 1.393' in _at,'OmniDraft: HM and per-task means below RelaySpec, quoted in Appendix A.1')
_sd2txt=''.join((P/'sections'/f'{_f}.tex').read_text() for _f in ['experiments','additional_results','sd2_main','prior_budgets','related','introduction','abstract'])
check(not re.search(r'steering (only|alone),? (with )?AUF|SD\$\^2\$ ?\+ ?AUF|AUF and KL|1\.249',_sd2txt),'SD2+AUF arm absent from the text')
check(not re.search(r'SD\$\^2\$[^\n]{0,40}AUF',(P/'generated/x_sd2cost.tex').read_text()+(P/'generated/x_sd2seeds.tex').read_text()+(P/'generated/sd2_rows.tex').read_text()),'SD2+AUF arm absent from SD2 tables')
_g=lambda arm:[S2['means'][f'{d}/relayspec']/S2['means'][f'{d}/{arm}']-1 for d in ['gsm8k','kicad','nanocoder']]
check(f"{100*min(_g('sd2_full')):.1f}--{100*max(_g('sd2_full')):.1f}"=='3.5--10.2' and f"{100*min(_g('sd2_kl')):.1f}--{100*max(_g('sd2_kl')):.1f}"=='9.9--20.8','SD2: quoted per-task margins')
check('outperforms SD$^2$ by 3.6--10.2\\% even when SD$^2$ also fine-tunes the drafter' in (P/'sections/abstract.tex').read_text(),'SD2: abstract margin present (from the rounded Table 4 means)')
_r3=lambda x:round(x,3)
_gt=[_r3(S2['means'][f'{d}/relayspec'])/_r3(S2['means'][f'{d}/sd2_full'])-1 for d in ['gsm8k','kicad','nanocoder']]
check(f"{100*min(_gt):.1f}--{100*max(_gt):.1f}"=='3.6--10.2','SD2: abstract 3.6--10.2 margin matches the rounded table means')
_go=[S2['means'][f'{d}/relayspec']/S2['means'][f'{d}/omnidraft']-1 for d in ['gsm8k','kicad','nanocoder']]
check(f"{100*min(_go):.1f}--{100*max(_go):.1f}"=='1.9--52.4' and 'outperforms OmniDraft by 1.9--52.4\\%' in (P/'sections/abstract.tex').read_text(),'OmniDraft: abstract margin 1.9-52.4% from per-task means')
check(round(626.57/32.77)==19 and round(44.57/32.77-1,2)==0.36,'SD2: 19x and 36% parameter ratios')
C2=S2['cost'];fr=[C2[f'SD² (drafter fine-tuned)/KL/{d}']['seconds']/C2[f'RelaySpec/AUF/{d}']['seconds'] for d in ['GSM8K','KiCad','NanoCoder']]
check(round(min(fr),1)==1.5 and round(max(fr),1)==2.1,'SD2: 1.5-2.1x longer fits for drafter fine-tuning')
# E4 bridge profiling.
for path,h in json.loads((P/'audit/e4_hashes.json').read_text()).items():
    check(hashlib.sha256((R/path).read_bytes()).hexdigest()==h,'E4 source hash: '+path)
E4=json.loads((P/'audit/e4_data.json').read_text())
check(round(100*E4['fraction_range'][0],1)==2.0 and round(100*E4['fraction_range'][1],1)==4.1 and E4['all_outputs_equal'] and round(E4['bound_max'],2)==1.04,'E4: quoted bridge share and bound')
check('2.0--4.1\\%' in (P/'sections/experiments.tex').read_text(),'E4: main-text bridge share present')
# Held-out Chat cohort.
for path,h in json.loads((P/'audit/fresh_hashes.json').read_text()).items():
    check(hashlib.sha256((R/path).read_bytes()).hexdigest()==h,'Fresh cohort source hash: '+path)
FR=json.loads((P/'audit/fresh_data.json').read_text()); at=(P/'sections/additional_results.tex').read_text()
check(f"{FR['mean']:.3f} of native" in at,'Fresh cohort: quoted ratio')
check(f"{FR['math_lo']:.3f}--{FR['math_hi']:.3f} of native" in at,'Fresh cohort: quoted MATH ratios')
# Spec-Bench (T1): mixed, math and chat fits.
for path,h in json.loads((P/'audit/specbench_hashes.json').read_text()).items():
    check(hashlib.sha256((R/path).read_bytes()).hexdigest()==h,'Spec-Bench source hash: '+path)
SBD=json.loads((P/'audit/specbench_data.json').read_text())
check(round(100*SBD['mixed'],1)==99.4 and round(100*SBD['math'],1)==94.6 and SBD['all_equal'],'Spec-Bench: mixed 99.4%, math 94.6%, identical outputs')
check('99.4\\% of native throughput on Spec-Bench' in (P/'sections/abstract.tex').read_text() and 'reaches 99.4\\% of native throughput (Table~\\ref{tab:specbench})' in (P/'sections/experiments.tex').read_text(),'Spec-Bench: abstract and Section 4.3 numbers present')
check('app:specbench' not in (P/'sections/additional_results.tex').read_text()+(P/'sections/experiments.tex').read_text(),'Spec-Bench: appendix section removed by the authors')
# DGX Spark hardware table.
for path,h in json.loads((P/'audit/spark_hashes.json').read_text()).items():
    check(hashlib.sha256((R/path).read_bytes()).hexdigest()==h,'Spark source hash: '+path)
SD=json.loads((P/'audit/spark_data.json').read_text())
check(all(v['x_ar'] and v['ratio']>1 for v in SD.values()),'Spark: ratios and xAR present for all three LoRAs')
check(all(SD[d]['ratio']>1 for d in SD),'Spark: gains hold on the second platform')
check(all(f"{SD[d]['ratio']:.2f}$\\times$" in (P/'sections/experiments.tex').read_text() and f"{SD[d]['l40s_ratio']:.2f}$\\times$" in (P/'sections/experiments.tex').read_text() for d in SD),'Spark: Section 4.10 ratios')
# LongBench long-input section removed by the authors (2026-09-26): it must not reappear.
xt=(P/'sections/additional_results.tex').read_text()
check('app:longbench' not in xt+(P/'sections/experiments.tex').read_text()+(P/'sections/conclusion.tex').read_text()+(P/'main.tex').read_text() and 'x_longbench' not in xt,'LongBench: section removed from the paper')
aux=(P/'main.aux').read_text();log=(P/'main.log').read_text()
_pdf=(P/'main.pdf').read_bytes()
check(re.search(rb"D:\d{14}[+-]\d\d'",_pdf) is None,'Anonymity: PDF dates carry no local time-zone offset')
# Section 5 / Appendix (theory): closed-form residual vs same-dataset x-native, and supervised positions per input dimension.
_dm2=json.loads((P/'audit/expansion_data.json').read_text())['domain']
_ce=[v['cf_context_loss'] for v in _dm2.values()];_xr=[v['fit_ratio'] for v in _dm2.values()]
_mc,_mx=statistics.mean(_ce),statistics.mean(_xr)
_pr=sum((a-_mc)*(b-_mx) for a,b in zip(_ce,_xr))/(sum((a-_mc)**2 for a in _ce)*sum((b-_mx)**2 for b in _xr))**.5
_an=(P/'sections/analysis.tex').read_text();_th=(P/'sections/theory.tex').read_text()
check(f'{_pr:.2f}'=='-0.91' and 'Pearson correlation is $-0.91$' in _th,'Theory: residual/throughput correlation')
_own={(r[0],r[1]):float(r[4]) for r in D['ownbanks']['rows']}
_sh=lambda r:(float(r[4])-_own[(r[0],'native')])/(_own[(r[0],'full')]-_own[(r[0],'native')])
_r256=sorted(round(100*_sh(r)) for r in D['rankhigh']['rows'] if r[1]=='delta_rank rank=256')
_r1=sorted(round(100*_sh(r)) for r in D['ranklow']['rows'] if r[1]=='delta_rank rank=1')
_pb=(P/'sections/probes.tex').read_text()
check(_r256==[93,98] and _r1==[29,29] and '93--98\\%' in _an and '93--98\\%' in _pb and 'about 29\\%' in _pb,'Analysis: rank-256 corrections keep 93-98% and rank 1 about 29% of the acceptance gain')
check('32B' not in _an+_th+_pb and '5{,}120' not in _an+_th,'Qwen3-32B removed (experiment cancelled)')
check(all(f'& {v["cf_context_loss"]:.3f} & {v["fit_ratio"]:.3f}' in _th for v in _dm2.values()),'Theory: residual table matches data')
_C=json.loads((R/'experiments/mixed_fit_t1_20260925/data/sources/T1_cohort.json').read_text())['rows']
_per=statistics.mean(((r['length']-r['response_length'])+3)//4+(r['response_length']+3)//4 for r in _C)
check(f'{_per:.1f}'=='329.5' and f"{statistics.mean(r['length'] for r in _C):,.0f}"=='1,315' and '329.5 supervised positions' in _th,'Theory: supervised positions per trajectory')
# Every appendix section and subsection is linked from the main text (authors, 2026-09-26).
_lab={m.group(1):m.group(2) for m in re.finditer(r'\\newlabel\{(app:[^}]*)\}\{\{([^}]*)\}',aux)}
_refs=set()
for _n in ['abstract','introduction','related','method','experiments','analysis','limitations','conclusion','main_table','same_domain_table','cross_domain_table','specbench_table','sd2_main']:
    _refs|=set(re.findall(r'\\ref\{(app:[^}]*)\}',(P/'sections'/f'{_n}.tex').read_text()))
_linked={_lab[r] for r in _refs if r in _lab}
for _s in sorted(set(re.findall(r'\\contentsline \{(?:sub)?section\}\{\\numberline \{([A-Z](?:\.\d+)?)\}',aux))):
    check(_s in _linked or any(l.startswith(_s+'.') for l in _linked),'Appendix '+_s+' is linked from the main text')
# Appendix F fit-time table matches the Section 4.5 averages; Appendix G n/d_t column matches 329.5 positions per trajectory.
_ft=json.loads((P/'audit/fit_times.json').read_text())
check(f"{_ft['lora_minutes']:.1f}"=='4.6' and f"{_ft['cross_minutes']:.1f}"=='18.0' and f"{_ft['lora_gpu_h']:.2f}"=='0.15' and f"{_ft['cross_gpu_h']:.2f}"=='0.60','Appendix F fit-time table matches Section 4.5')
for _r in re.findall(r'^([\d,]+) & ([\d.,]+) & [\d.]+ & [\d.]+ & [\d.]+ & [\d.]+\\\\$',_th,re.M):
    _v=int(_r[0].replace(',',''))*_per/4096
    check(_r[1]==(f'{_v:.1f}' if _v<10 else f'{_v:,.0f}'),'Appendix G n/d_t for '+_r[0]+' trajectories')
check('change little' not in _an,'Analysis: unsupported LoRA hidden-state claim removed')
check('On Spec-Bench~\\citep{xia2024survey}' in (P/'sections/experiments.tex').read_text(),'Spec-Bench is cited in the main text')
# Frozen by the authors on 2026-09-26: abstract, Sections 1-3 and Figure 1 must equal the snapshot.
_fz=P/'audit/frozen_20260926'
for _l in (_fz/'SHA256SUMS').read_text().splitlines():
    _h,_n=_l.split(maxsplit=1); _src=(P/'figures'/_n) if _n.startswith('relayspec_overview') else (P/'sections'/_n)
    check(hashlib.sha256(_src.read_bytes()).hexdigest()==_h,'Frozen text unchanged: '+_n)
check(re.search(r'\\newlabel\{main-text-end\}\{\{\d+\}\{9\}',aux) is not None,'Main text remains nine pages')
check('undefined references' not in log and 'undefined citations' not in log,'No unresolved LaTeX citations/references')
text=subprocess.check_output(['pdftotext','-layout',str(P/'main.pdf'),'-'],text=True)
check('??' not in text,'No unresolved reference markers in PDF')
mt=(P/'main.tex').read_text()
import glob
check(not any(re.search(r'\\vspace\{-',Path(f).read_text()) for f in glob.glob(str(P/'sections/*.tex'))+glob.glob(str(P/'generated/*.tex'))+[str(P/'main.tex')]) and not re.search(r'\\setlength\{\\(textfloatsep|floatsep|intextsep|abovecaptionskip|belowcaptionskip|textheight|textwidth|topmargin|oddsidemargin|baselineskip)\}|\\setlist|baselinestretch|\\usepackage(\[[^]]*\])?\{geometry\}',mt),'No layout-parameter overrides or negative vertical spacing')
check('\\def\\@maketitle' not in mt and '\\lhead{}' not in mt and 'Under review as a conference paper at ICLR 2027' in text and 'Anonymous authors' in text,'Official ICLR 2027 title block and running header are used unmodified')
for leak in ['Turing','turing.iiit','yashas','kotre','priyesh','IIIT','kinglacto','/home/','/scratch/']:
    check(leak.lower() not in text.lower(),'Anonymity: no '+leak+' in PDF')
for p in [P/'sections/evidence_detail.tex',P/'sections/recipe_detail.tex',P/'sections/serving_detail.tex']:
    check(not re.search(r'(?<!\\)%',p.read_text()), 'No accidental percent comments: '+p.name)
check(all((P/'generated'/f'{k}.tex').exists() for k in D),'All generated appendix tables included on disk')
report={'checks_passed':len(checks),'generated_tables':len(D),'main_caption_links':caption_count,'checks':checks,'scope':'Saved measurements, formulas, transcription and compilation; no new runs or independent reproduction.'}
(P/'audit/verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(f'Passed {len(checks)} checks; {len(D)} generated tables, {caption_count} main captions linked.')
