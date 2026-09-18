"""Reuse validated first32 target continuations and dense features without copies."""
from common import *
for folder,extensions in [('rollouts',['.json']),('features',['.pt','.json'])]:
 (R/folder/'full').mkdir(parents=True,exist_ok=True)
 for ext in extensions:
  source=R/folder/'check_native'/('00000'+ext);assert source.exists()
  dst=R/folder/'full'/source.name
  if not dst.exists():dst.symlink_to(Path('../check_native')/source.name)
