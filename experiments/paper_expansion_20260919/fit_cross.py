"""Five-map full MSE, selected record manifest; original reconstruction and export."""
import argparse,contextlib,math,random,signal,sys,time
from common import *
from cross_data import batch

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    execution_guard(preflight=a.preflight)
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from safetensors.torch import save_file
    m=read(resolve(a.manifest));assert m['fraction']==.25
    count=len(m['items']);assert len({r['id'] for r in m['items']})==count
    assert count>=16 if a.preflight else count==16384 and not m.get('preflight_only',False)
    old=ROOT/'experiments/dflash_phase2_20260913'
    sys.path.insert(0,str(old))
    from interfaces import Interface,Reconstruction
    # Load tensors without importing old common.py into this experiment's namespace.
    from safetensors.torch import load_file
    c=read(old/'configs'/f"{m['pair']}.json");src=resolve(c['source_draft'])
    weights=load_file(str(src/'model.safetensors'));cfg=read(src/'config.json')
    rank=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==2
    torch.cuda.set_device(rank);dist.init_process_group('nccl');torch.manual_seed(42)
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    interface=Interface(weights['fc.weight'].cuda(),c['target_width_expected'],'fivew').cuda()
    raw=Reconstruction(interface,weights['hidden_norm.weight'].cuda(),cfg['rms_norm_eps']).cuda()
    model=DDP(raw,device_ids=[rank],broadcast_buffers=False)
    run_id=f"{m['pair']}_subset{m['subset_seed']}_fivew"
    contract=digest(dict(manifest=m,config=c,sources=source_hashes(),interface_sha=sha(old/'interfaces.py')))
    if not a.preflight:require_release(HERE/'validation'/f'{run_id}_release.json',contract)
    out=HERE/('preflight' if a.preflight else 'fits')/run_id;out.mkdir(parents=True,exist_ok=True)
    opt=torch.optim.AdamW(raw.parameters(),lr=.001,weight_decay=0,fused=True)
    order=[]
    for epoch in range(3):
        part=list(range(count));random.Random(42+epoch).shuffle(part);order+=part
    stop=[False]
    for sig in [signal.SIGTERM,signal.SIGUSR1]:signal.signal(sig,lambda *_:stop.__setitem__(0,True))
    resume=out/'resume.pt';start=0;elapsed=0.;history=[]
    if resume.exists():
        r=torch.load(resume,weights_only=False,map_location='cpu');assert r['contract']==contract
        raw.load_state_dict(r['model']);opt.load_state_dict(r['optimizer']);start=r['step'];elapsed=r['seconds'];history=r['history']
    torch.cuda.synchronize();t0=time.perf_counter();steps=2 if a.preflight else 6144
    for step in range(start,steps):
        opt.zero_grad(set_to_none=True);value=0.
        for micro in range(2):
            ix=order[step*8+micro*4+rank*2:step*8+micro*4+rank*2+2]
            with model.no_sync() if micro==0 else contextlib.nullcontext():
                loss=model(*batch(m['items'],ix));assert torch.isfinite(loss);(loss/2).backward();value+=float(loss.detach())/2
        torch.nn.utils.clip_grad_norm_(raw.parameters(),1,error_if_nonfinite=True)
        k=step+1;lr=.001*min(1,k/(.05*6144))*.5*(1+math.cos(math.pi*max(0,(k-.05*6144)/(.95*6144))))
        for g in opt.param_groups:g['lr']=lr
        opt.step();value=torch.tensor(value,device='cuda');dist.all_reduce(value);value/=2
        stopped=torch.tensor(int(stop[0]),device='cuda');dist.all_reduce(stopped,op=dist.ReduceOp.MAX)
        if rank==0 and (k==1 or k%10==0 or k==steps):
            r=dict(step=k,total_steps=steps,loss=float(value),seconds=elapsed+time.perf_counter()-t0)
            history.append(r);write(out/'progress.json',r);print(run_id,r,flush=True)
        if k%128==0 or k==steps or int(stopped):
            if rank==0:
                torch.save(dict(model=raw.state_dict(),optimizer=opt.state_dict(),step=k,seconds=elapsed+time.perf_counter()-t0,history=history,contract=contract),resume.with_suffix('.tmp'))
                resume.with_suffix('.tmp').replace(resume)
            dist.barrier()
        if int(stopped):raise SystemExit('Saved resumable checkpoint')
    torch.cuda.synchronize();seconds=elapsed+time.perf_counter()-t0
    if rank==0:
        ex=out/'export';ex.mkdir(exist_ok=True)
        save_file({'fc.weight':interface.folded().detach().bfloat16().cpu().contiguous()},str(ex/'overrides.safetensors'))
        torch.save(dict(maps=interface.maps().detach().cpu(),fusion=interface.fusion.cpu()),out/'interface.pt')
        write(ex/'export.json',dict(pair=m['pair'],kind='fivew',base_draft=c['source_draft'],embedding_head_model=c['source_model'],layers=c['target_layers'],expansion_contract=contract))
        write(out/'summary.json',dict(complete=True,preflight=a.preflight,contract=contract,training_seconds=seconds,training_gpu_hours=2*seconds/3600,updates=steps,history=history))
    dist.barrier();dist.destroy_process_group()

if __name__=='__main__':main()
