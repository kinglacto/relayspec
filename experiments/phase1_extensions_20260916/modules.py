"""Same-width Phase1 interfaces: identity start, frozen pretrained fusion."""
import importlib.util
from pathlib import Path
import torch
from torch import nn
P=Path(__file__).resolve().parent.parent/'dflash_extensions_20260916/modules.py'
spec=importlib.util.spec_from_file_location('extension_interfaces',P);shared=importlib.util.module_from_spec(spec);spec.loader.exec_module(shared)
MLPInference=shared.MLPInference
class IdentityMapper(shared.Mapper):
 def __init__(self,fusion,layers,mlp=False,rank=256):
  super().__init__(fusion,fusion.shape[0],layers=layers,rank=rank,mlp=mlp)
  with torch.no_grad():self.W.copy_(torch.eye(self.ds,device=fusion.device).expand(layers,-1,-1))
class EagleMSE(shared.Loss):
 def __init__(self,fusion,gain,eps):super().__init__(IdentityMapper(fusion,3),gain,eps)
 @property
 def maps(self):return self.interface.W
 def folded(self):return self.interface.folded()
 def mapped(self,x):return self.interface.map_features(x)
