"""One workload/target per GPU; identical pinned runtime and fresh node06 controls."""
from common import *
import argparse, os, subprocess

CONDITIONS=[('math','math',['original','math_fusion','math_body','math_rank2','subtitle_fusion','subtitle_body','subtitle_rank2']),
 ('subtitle','subtitle',['original','math_fusion','math_body','math_rank2','subtitle_fusion','subtitle_body','subtitle_rank2']),
 ('math','base',['original','math_fusion','subtitle_fusion']),
 ('subtitle','base',['original','math_fusion','subtitle_fusion'])]

def run(w,t,v,tag,count):
    log=R/f'setup/{tag}_{w}_{t}_{v}.log'
    with log.open('a') as f:
        subprocess.run([sys.executable,str(R/'evaluate_r2.py'),'--workload',w,'--target',t,'--variant',v,
            '--tag',tag,'--model-tag','full','--count',str(count)],stdout=f,stderr=subprocess.STDOUT,check=True)
    side='ar' if v=='ar' else 'native' if v=='original' else 'mapped'
    d=json.loads((R/f'measurements/{tag}_{w}_{t}_{v}/{side}.json').read_text())
    assert d['complete'] and len(d['rows'])==count
    return d['rows']

def matches(rows,refs):
    return [x['group_id'] for x in rows if x['output_ids']!=refs[x['group_id']]['output_ids'] or x['finish_reason']!=refs[x['group_id']]['finish_reason']]

def worker(index):
    import torch
    assert torch.cuda.get_device_name()=='NVIDIA L40S'
    w,t,variants=CONDITIONS[index]
    # New-node smoke check against preserved node07 AR; all twenty learned-model
    # configurations already passed eight-prompt checks with this exact stack on L40S.
    previous={x['group_id']:x for x in json.loads((R/f'measurements/full_{w}_{t}_ar/ar.json').read_text())['rows']}
    for v in ['ar','original']:
        rr=run(w,t,v,'node06probe',8);bad=matches(rr,previous)
        put(R/f'validation/node06probe_{w}_{t}_{v}.json',{'passed':not bad,'exact':8-len(bad),'differences':bad})
        assert not bad
    refs={x['group_id']:x for x in run(w,t,'ar','node06full',128)}
    results={}
    for v in variants:
        rr=run(w,t,v,'node06full',128);bad=matches(rr,refs)
        results[v]={'exact':128-len(bad),'differences':bad}
        put(R/f'validation/node06full_{w}_{t}.json',results)
        assert not bad

def main():
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);a=p.parse_args()
    if a.index is not None:
        worker(a.index);return
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==4
    children=[]
    try:
        for i,device in enumerate(devices):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device)
            children.append(subprocess.Popen([sys.executable,str(Path(__file__)),'--index',str(i)],env=env))
        while children:
            for child in children[:]:
                code=child.poll()
                if code is not None:
                    assert code==0,f'Worker failed: {child.pid} exit{code}'
                    children.remove(child)
            if children:
                import time
                time.sleep(10)
    finally:
        for child in children:child.terminate()
        for child in children:child.wait()

if __name__=='__main__':main()
