"""Inventory only experiment data/checkpoints under spec_decode; never follow symlinks."""
from pathlib import Path
import os,json,stat,sys
base=Path('/tmp/yashas.kotre/spec_decode');rows=[]
prune={'envs','.venv','venv','.git','__pycache__','node_modules','cache','hf_cache','cache_safe_v1','ipc','upstream','wheelhouse'}
classes={'features','feature_cache','feature_caches','dense_features','rollouts','modules','exports','checkpoints','weights','artifacts'}
small={'.py','.sh','.json','.jsonl','.yaml','.yml','.toml','.md','.csv','.txt'}
for root,dirs,files in os.walk(base/'experiments',followlinks=False):
 for name in list(dirs):
  p=Path(root)/name
  if name in prune or name.startswith('cache_') or name.endswith('_cache') and name not in classes:
   dirs.remove(name);continue
  if p.is_symlink():
   rows.append({'path':str(p.relative_to(base)),'type':'symlink','target':os.readlink(p),'bytes':0});dirs.remove(name)
 for name in files:
  if name in {'username','account','HF_TOKEN','token','password'} or name.startswith('.env'):continue
  p=Path(root)/name;rel=p.relative_to(base);parts=set(rel.parts);st=p.lstat()
  if stat.S_ISLNK(st.st_mode):rows.append({'path':str(rel),'type':'symlink','target':os.readlink(p),'bytes':0});continue
  if not stat.S_ISREG(st.st_mode):continue
  category=next((x for x in ['features','feature_cache','feature_caches','dense_features','rollouts','modules','exports','checkpoints','weights','artifacts'] if x in parts),None)
  if category or p.suffix in {'.pt','.pth','.safetensors','.npy','.npz'} or 'rollout' in name.lower() or (p.suffix in small and st.st_size<=16*1024**2):
   rows.append({'path':str(rel),'type':'file','bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'category':category or 'provenance_or_checkpoint'})
print(json.dumps({'source_root':str(base),'files':rows,'bytes':sum(x['bytes'] for x in rows),'count':len(rows)},indent=2))
