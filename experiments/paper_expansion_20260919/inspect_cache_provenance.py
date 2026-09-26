"""CPU-only inspection of one canonical candidate per scope; no cache mutation."""
from common import *

def main():
    import torch
    torch.set_num_threads(2)
    assert not torch.cuda.is_available()
    node=os.environ['SLURMD_NODENAME']
    scopes=['4b_math','4b_nanocoder','8b_math','8b_codealpaca','T1','T2'] if node=='node08' else ['4b_kicad','T4']
    report=[]
    for scope in scopes:
        inv=read(HERE/'cache_inventory'/f'{scope}_subset43.json')
        rid=next(iter(inv['candidates']));item=inv['candidates'][rid][0]
        path=resolve(item.get('path',item.get('paired_path',item.get('target_path'))))
        d=torch.load(path,mmap=True,weights_only=True,map_location='cpu')
        values={}
        for key,value in d.items():
            if isinstance(value,torch.Tensor):values[key]=dict(shape=list(value.shape),dtype=str(value.dtype))
            elif key=='features':values[key]=dict(count=len(value),first_shape=list(value[0].shape))
            elif key=='rows':values[key]=dict(count=len(value),first_keys=list(value[0]),first_id=value[0].get('group_id'))
            elif isinstance(value,list):values[key]=dict(count=len(value),first=value[:3])
            else:values[key]=value
        meta=path.with_suffix('.json')
        report.append(dict(scope=scope,path=str(path),payload=values,sidecar=read(meta) if meta.is_file() else None))
    write(HERE/'validation'/f'cache_provenance_inspect_{node}.json',dict(node=node,job_id=os.environ['SLURM_JOB_ID'],cuda_visible=False,records=report))
    print(node,len(report),'cache schemas inspected without GPU use')

if __name__=='__main__':main()
