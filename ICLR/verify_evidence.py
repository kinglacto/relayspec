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
source=(P/'sections/main_table.tex').read_text()
body=source[source.index(r'\begin{tabular}'):source.index(r'\end{tabular}')+len(r'\end{tabular}')]
check(body.strip()==(P/'audit/table1_original.tex').read_text().strip(),'Table 1 original body preserved byte-for-byte')
main=rows(P/'sections/main_table.tex',8)
check(len(main)==17,'All 17 Table 1 workload rows present')
rr=json.loads((R/'experiments/dflash_transformers_20260912/results/rerun_table.json').read_text())
for row,domain in zip(main[:3],['math','kicad','nanocoder']):
    d={z['method']:z for z in rr if z['domain']==domain}
    m,n,a=(d[k] for k in ['maps_full','native','ar'])
    expected=[a['tokens_per_second'],m['tps_speedup_vs_ar'],m['mean_acceptance_length'],n['tps_speedup_vs_ar'],n['mean_acceptance_length'],m['tps_speedup_vs_native']]
    check(all(close(number(c),v) for c,v in zip(row[2:],expected)), 'Table 1 4B '+domain+' arithmetic and acceptance')
for row,domain in zip(main[3:5],['math','codealpaca']):
    d={z['method']:z for z in E['eight_standalone'] if z['domain']==domain}
    m,n,a=(d[k] for k in ['mapped','native','ar'])
    expected=[a['mean_rollout_tps'],m['speedup_vs_ar'],m['acceptance'],n['speedup_vs_ar'],n['acceptance'],m['speedup_vs_native']]
    check(all(close(number(c),v) for c,v in zip(row[2:],expected)), 'Table 1 8B '+domain+' arithmetic and acceptance')
tr=[r for r in rows(R/'paper/phase2/generated/transfer_main.tex',9) if r[0]!='T3']
for row,t in zip(main[5:],tr):
    # The canonical transfer summary rounds TPS before publication.
    expected=[number(t[2]),number(t[5]),number(t[8]),number(t[3])/number(t[2]),number(t[7]),number(t[6])]
    check(all(close(number(c),v,.008) for c,v in zip(row[2:],expected)), 'Table 1 transfer '+t[0]+'/'+t[1])
placement=(P/'sections/ablation_main.tex').read_text()
for label,arch in [('Five per-stream maps','maps_full'),('Fused projection update','fusion_delta'),('Drafter-transformer LoRA','body_r128'),('Joint map over all streams','joint'),('Rank-128 whole maps','maps_r128')]:
    z=[r for r in E['ablation'] if r['loss']=='AUF' and r['arch']==arch]
    check(len(z)==3,'Three placement domains: '+arch)
    line=next(l for l in placement.splitlines() if l.startswith(label+' &'))
    cells=line.split('&')
    check(close(number(cells[-1]),statistics.harmonic_mean([1+r['gain']/100 for r in z]),.0006),'Placement harmonic mean: '+arch)
    for cell,d in zip(cells[2:5],['math','kicad','nanocoder']):
        check(close(number(cell),next(r['gain'] for r in z if r['domain']==d),.051),'Placement gain: '+arch+'/'+d)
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
for row,domain in zip(rows(P/'sections/eagle_main.tex',7),['GSM8K','NanoCoder','KiCad']):
    r=next(r for r in D['eagle1']['rows'] if r[0]==domain)
    expected=[float(r[2]),float(r[3]),float(r[3])/float(r[2]),float(r[4]),float(r[5])]
    check(all(close(number(v),x) for v,x in zip(row[2:],expected)), 'EAGLE own-native comparison: '+domain)
for label,mode in [('Unadapted $z_0$','native'),('Full RelaySpec','full'),('Parallel correction','radial'),('Perpendicular','perpendicular')]:
    line=next(l for l in (P/'sections/analysis.tex').read_text().splitlines() if l.startswith(label+'&'))
    values=[float(next(r[4] for r in D['direction']['rows'] if r[0]==d and r[1]==mode)) for d in ['GSM8K','NanoCoder']]
    check(all(close(number(v),x,.0006) for v,x in zip(line.split('&')[1:],values)), 'Matched dynamic direction control: '+mode)

# Compare every displayed dense-serving throughput with the saved client records.
for line in (P/'sections/serving.tex').read_text().splitlines():
    c=line.split('&')
    if len(c)!=7 or not c[0].strip().isdigit():continue
    clients=int(c[0]); vals=[]
    for metric in ['aggregate_serving_tps','mean_request_tps']:
        for method in ['ar','native','mapped']:
            match=[z for z in E['serving'] if z['size']=='qwen4b' and z['policy']=='oracle' and z['concurrency']==clients and z['method']==method]
            check(len(match)==1,f'Dense serving source unique: c{clients}/{method}/{metric}')
            vals.append(match[0][metric])
    check(all(close(number(v),x) for v,x in zip(c[1:],vals)),f'Dense serving plot/table data: c{clients}')
# Ensure all main tables/figures point readers to the detailed appendix.
mainnames=['introduction','method','main_table','efficiency_table','ablation_main','eagle_main','experiments','analysis']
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
aux=(P/'main.aux').read_text();log=(P/'main.log').read_text()
check(r'\newlabel{main-text-end}{{6}{9}' in aux,'Main text remains nine pages')
check('undefined references' not in log and 'undefined citations' not in log,'No unresolved LaTeX citations/references')
text=subprocess.check_output(['pdftotext','-layout',str(P/'main.pdf'),'-'],text=True)
check('??' not in text,'No unresolved reference markers in PDF')
for p in [P/'sections/evidence_detail.tex',P/'sections/recipe_detail.tex',P/'sections/serving_detail.tex']:
    check(not re.search(r'(?<!\\)%',p.read_text()), 'No accidental percent comments: '+p.name)
check(all((P/'generated'/f'{k}.tex').exists() for k in D),'All generated appendix tables included on disk')
report={'checks_passed':len(checks),'generated_tables':len(D),'main_caption_links':caption_count,'checks':checks,'scope':'Saved measurements, formulas, transcription and compilation; no new runs or independent reproduction.'}
(P/'audit/verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(f'Passed {len(checks)} checks; {len(D)} generated tables, {caption_count} main captions linked.')
