from pathlib import Path
import importlib.util,json,sys,types
import torch
R=Path(__file__).resolve().parents[3]
def load(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('old_modules',R/'experiments/dflash_cross_size/src/sweep/modules.py')
new=load('new_interfaces',R/'experiments/dflash_phase2_20260913/interfaces.py')
torch.manual_seed(42);ds,dt=8,12;F=torch.randn(ds,5*ds);gain=torch.rand(ds)+.5
spec=types.SimpleNamespace(fusion='added',order='linear')
a=old.Context(F,gain,spec,d8=dt,d4=ds)
b=new.Interface(F,dt,'fivew');rec=new.Reconstruction(b,gain,1e-6)
with torch.no_grad():b.W.copy_(torch.stack([m.weight for m in a.maps]))
x=torch.randn(3,7,5*dt);y=torch.randn(3,7,5*ds);mask=torch.tensor([[1]*7,[1]*4+[0]*3,[1]+[0]*6],dtype=torch.float32)
old_per_position=a.loss(x.reshape(-1,5*dt),y.reshape(-1,5*ds)).reshape(3,7)
la=((old_per_position*mask).sum(-1)/mask.sum(-1)).mean();lb=rec(x,y,mask)
la.backward();lb.backward();ga=torch.stack([m.weight.grad for m in a.maps]);gb=b.W.grad
fa=old.context_export(a)[0];fb=b.folded()
result={'scope':'CPU FP32 reduced-width numerical check, identical supplied weights/inputs; not a full GPU inference validation','old_loss':float(la),'new_loss':float(lb),'loss_abs_difference':float((la-lb).abs()),'gradient_max_abs_difference':float((ga-gb).abs().max()),'folded_matrix_max_abs_difference':float((fa-fb).abs().max()),'explicit_vs_folded_output_max_abs_difference':float((b(x)-torch.nn.functional.linear(x,fb)).abs().max())}
assert torch.allclose(la,lb,atol=1e-6,rtol=1e-6)
assert torch.allclose(ga,gb,atol=2e-6,rtol=2e-5)
assert torch.equal(fa,fb)
result['passed']=True
(Path(__file__).parent/'math_check.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
