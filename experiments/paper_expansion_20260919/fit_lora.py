"""Selected AUF recipe with explicit subset manifests and pinned historical models.

Only the record selection and output location change. Original model/objective/export
functions are imported; no edits to historical experiment directories are made.
"""
import argparse
import contextlib
import importlib.util
import math
import random
import signal
import sys
import time
from collections import OrderedDict
import common as expansion
from common import *

def load_model(size, domain, kind):
    source = ROOT/'experiments'/('dflash_auf32_20260912' if size == '4b' else 'dflash_qwen8b_20260913')
    if kind == 'maps_r128':
        source = ROOT/'experiments/dflash_five_ba32_20260912'
    elif kind == 'joint_auf':
        source = ROOT/'experiments/dflash_jointw32_20260912'
    os.environ.update(SD_DOMAIN=domain, SD_OBJECTIVE='auf', SD_ANCHORS='32')
    if kind == 'joint_auf':
        # Historical joint module asserts its default family name on import,
        # then build('joint_auf') explicitly installs AUF and clears decay.
        os.environ['SD_OBJECTIVE']='decay7'
    # Historical modules deliberately import their own common/model/objectives names.
    del sys.modules['common']
    sys.path.insert(0, str(source))
    import model
    built = model.build(kind)
    assert built[0].loss_decay_gamma is None, 'AUF must not retain positional decay'
    pins = {str(source/'model.py'): sha(source/'model.py'),
            str(source/'objectives.py'): sha(source/'objectives.py')}
    if kind == 'joint_auf':
        pins[str(ROOT/'experiments/dflash_jointw32_20260912/model.py')] = sha(ROOT/'experiments/dflash_jointw32_20260912/model.py')
    return built, model.export, pins

def batches(items, epoch, rank, width, cap):
    import torch
    cache = OrderedDict()
    chunks = [items[i:i+32] for i in range(0, len(items), 32)]
    rng = random.Random(42 + epoch)
    rng.shuffle(chunks)
    for pi, entries in enumerate(chunks):
        order = list(range(len(entries)))
        rng.shuffle(order)
        order.sort(key=lambda i: entries[i]['length']//64)
        for start in range(0, len(order), 2):
            if (pi*16 + start//2) % 2 != rank:
                continue
            chosen = [entries[i] for i in order[start:start+2]]
            seq = max(e['length'] for e in chosen)
            ids = torch.zeros(len(chosen), seq, dtype=torch.long)
            h = torch.zeros(len(chosen), seq, width, dtype=torch.bfloat16)
            mask = torch.zeros(len(chosen), seq)
            for j, e in enumerate(chosen):
                path = str(resolve(e['path']))
                if path not in cache:
                    cache[path] = torch.load(path, mmap=True, weights_only=True, map_location='cpu')
                    if len(cache) > 4:
                        cache.popitem(last=False)
                cache.move_to_end(path)
                s = cache[path]
                row = s['rows'][e['row']]
                n = e['length']
                assert row['group_id'] == e['id']
                assert n == min(len(row['full_ids']), len(row['prompt_token_ids']) + cap)
                ids[j,:n] = torch.tensor(row['full_ids'][:n])
                h[j,:n] = s['features'][e['row']][:n]
                mask[j,len(row['prompt_token_ids']):n] = 1
            yield ids.cuda(), h.cuda(), mask.cuda()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--kind', choices=['maps_full','fusion_delta','body_r128','joint_auf','maps_r128'], default='maps_full')
    p.add_argument('--size', choices=['4b','8b'], default='4b')
    p.add_argument('--preflight', action='store_true')
    a = p.parse_args()
    execution_guard(preflight=a.preflight)
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    m = read(resolve(a.manifest))
    assert m['contract']==digest({k:v for k,v in m.items() if k!='contract'})
    assert m['size']==a.size
    assert m['response_cap'] == 4096
    if a.preflight:
        assert m['presentations'] >= 16
    else:
        assert m['presentations'] == 4096 and not m.get('preflight_only',False)
    rank = int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE']) == 2
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    torch.manual_seed(42)
    ((raw,cfg), export, pins) = load_model(a.size,m['domain'],a.kind)
    run_id = a.size + '_' + identity(m['domain'], m['subset_seed'], a.kind)
    contract = digest(dict(manifest=m['contract'], kind=a.kind, size=a.size, pins=pins,
                           implementation=source_hashes(), lr=1e-4, epochs=1, batch=8, anchors=32))
    gate = HERE/'validation'/f'{run_id}_release.json'
    if not a.preflight:
        require_release(gate, contract)
    out = HERE/('preflight' if a.preflight else 'fits')/run_id
    out.mkdir(parents=True, exist_ok=True)
    if (out/'summary.json').exists():
        saved=read(out/'summary.json')
        assert saved['contract']==contract
        if saved['complete']:
            dist.destroy_process_group()
            return
    raw.train()
    parameters = [x for x in raw.parameters() if x.requires_grad]
    assert parameters
    model = DDP(raw, device_ids=[rank], broadcast_buffers=False)
    opt = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0, fused=True)
    resume = out/'resume.pt'
    start = 0
    elapsed = 0.
    history = []
    k = 0
    if resume.exists():
        state = torch.load(resume, weights_only=False, map_location='cpu')
        assert state['contract'] == contract
        raw.draft_model.load_state_dict(state['parameters'], strict=False)
        opt.load_state_dict(state['optimizer'])
        start, elapsed, history = state['step'],state['seconds'],state['history']
        k = start
    stop = [False]
    signal.signal(signal.SIGUSR1, lambda *_: stop.__setitem__(0,True))
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0,True))
    items = m['items']
    if a.preflight:
        # Bound cost; cover both short and long real response records.
        ordered = sorted(items, key=lambda e:e['length'])
        items = ordered[:8] + ordered[-8:]
    steps = 2 if a.preflight else 512
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    losses = []
    frozen_before = {k:v.detach().clone() for k,v in raw.draft_model.named_parameters()
                     if not v.requires_grad} if a.preflight else {}
    for bi, batch in enumerate(batches(items,0,rank,12800 if a.size=='4b' else 20480,4096)):
        if bi < start*2:
            continue
        torch.manual_seed(42000 + rank*3000 + bi)
        with model.no_sync() if bi % 2 == 0 else contextlib.nullcontext():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, _, _ = model(*batch, collect_detailed_metrics=False)
            assert torch.isfinite(loss)
            (loss/2).backward()
        losses.append(float(loss.detach()))
        if bi % 2 == 0:
            continue
        k = bi//2 + 1
        grad = torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
        # Preflight uses the FULL 512-step schedule; not a compressed two-step LR.
        lr = 1e-4 * min(1,k/(.05*512)) * .5*(1+math.cos(math.pi*max(0,(k-.05*512)/(.95*512))))
        for g in opt.param_groups:
            g['lr'] = lr
        opt.step()
        opt.zero_grad(set_to_none=True)
        value = torch.tensor(sum(losses[-2:])/2, device='cuda')
        dist.all_reduce(value)
        value /= 2
        if rank == 0:
            row = dict(step=k,total_steps=steps,loss=float(value),lr=lr,
                       seconds=elapsed+time.perf_counter()-t0)
            if k==1 or k%10==0 or k==steps:
                history.append(row)
                write(out/'progress.json',row)
                print(run_id, row, flush=True)
        stopped = torch.tensor(int(stop[0]),device='cuda')
        dist.all_reduce(stopped,op=dist.ReduceOp.MAX)
        if k%32==0 or k==steps or int(stopped):
            if rank==0:
                state = dict(contract=contract,step=k,seconds=elapsed+time.perf_counter()-t0,
                             history=history,optimizer=opt.state_dict(),
                             parameters={n:x.detach().cpu().clone() for n,x in raw.draft_model.named_parameters() if x.requires_grad},
                             rng_contract='fixed seed42 initialization; anchor=42000+rank*3000+microbatch',
                             subset_manifest=m)
                torch.save(state,resume.with_suffix('.tmp'))
                resume.with_suffix('.tmp').replace(resume)
            dist.barrier()
        if int(stopped):
            raise SystemExit('Checkpoint saved on termination signal')
        if k==steps:
            break
    assert k==steps
    torch.cuda.synchronize()
    seconds=elapsed+time.perf_counter()-t0
    if a.preflight:
        assert all(torch.equal(frozen_before[n],x) for n,x in raw.draft_model.named_parameters() if not x.requires_grad)
    if rank==0:
        export(raw,cfg,a.kind,out/'export')
        summary=dict(complete=True,preflight=a.preflight,contract=contract,
                     training_seconds=seconds,training_gpu_hours=2*seconds/3600,
                     updates=k,source_hashes=pins,manifest_contract=m['contract'],
                     recipe=dict(examples=4096,epochs=1,lr=1e-4,anchors=32,global_batch=8,
                                 microbatch=2,accumulation=2,seed=42,objective='auf'),
                     trainable_parameters=sum(x.numel() for x in parameters),
                     finite_gradients=True,frozen_parameters_unchanged=a.preflight,
                     peak_gpu_bytes=torch.cuda.max_memory_allocated(),history=history)
        write(out/'summary.json',summary)
    dist.barrier()
    dist.destroy_process_group()

if __name__ == '__main__':
    main()
