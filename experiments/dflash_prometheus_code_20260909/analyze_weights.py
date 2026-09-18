"""Effective fusion-update spectrum; no new fitting or feature probes."""
from common import *
import torch
s=torch.load(R/'modules/full/fusion_r56/final.pt',weights_only=True,map_location='cpu');A=next(v for k,v in s.items() if 'lora_A' in k).float();B=next(v for k,v in s.items() if 'lora_B' in k).float();_,rb=torch.linalg.qr(B);_,ra=torch.linalg.qr(A.T);sv=torch.linalg.svdvals(rb@ra.T);e=sv.square();put(R/'results/weight_spectrum.json',{'singular_values':sv.tolist(),'energy_top1':float(e[0]/e.sum()),'energy_top2':float(e[:2].sum()/e.sum()),'definition':'SVD of effective BA, via thin QR. Weight energy, not functional importance or speed.'})
