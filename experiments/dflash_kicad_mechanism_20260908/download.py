"""Local-first immutable adapter/dataset download with SHA256 manifests."""
from prepare import *
import shutil,time

def main():
 pin=json.loads((R/'setup/provenance.json').read_text())['revision']
 tasks=[('adapter/'+f,f'https://huggingface.co/{MODEL}/resolve/{pin}/{f}') for f in ['adapter_config.json','adapter_model.safetensors','tokenizer.json','tokenizer_config.json','chat_template.jinja']]
 rev='52ce8608c3c0fd2f1b6b68e93b8784b88bc92373'
 tasks += [('data/'+f,f'https://huggingface.co/datasets/{DATA}/resolve/{rev}/{f}') for f in ['train.jsonl','train_tool_augmented.jsonl']]
 def one(pair):
  name,url=pair;p=R/name;p.parent.mkdir(parents=True,exist_ok=True)
  if not p.exists():
   with urllib.request.urlopen(url,timeout=180) as src,p.with_suffix('.part').open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
   p.with_suffix('.part').replace(p)
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
  d=dict(path=name,url=url,bytes=p.stat().st_size,sha256=h.hexdigest());print(json.dumps(d),flush=True);return d
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:files=list(pool.map(one,tasks))
 (R/'setup/downloads.json').write_text(json.dumps(files,indent=2)+'\n')
if __name__=='__main__':main()
