from model import *
from truncate import factors
torch.backends.cuda.matmul.allow_tf32=False
parent=R.parent/'dflash_kicad_mapping_20260908';s=torch.load(parent/'modules/full/fusion_r56/final.pt',weights_only=True,map_location='cuda');delta=s['fc.lora_B.default.weight']@s['fc.lora_A.default.weight'];b,a=factors(delta,2)
w=load_file(PAIR/'draft/model.safetensors');w['fc.weight']=(w['fc.weight'].float().cuda()+delta-b@a).cpu().bfloat16().contiguous();dst=R/'exports/kicad_s42/fusion_tail2';dst.mkdir(parents=True,exist_ok=True);save_file(w,str(dst/'model.safetensors'));(dst/'config.json').write_text((PAIR/'draft/config.json').read_text());put(R/'modules/kicad_s42/fusion_tail2/summary.json',{'source':'prior full KiCad rank56 fit','method':'remove top two singular components of raw FP32 BA; preserve F0','remaining_update_energy':float((delta-b@a).square().sum()/delta.square().sum())})
