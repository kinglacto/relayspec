"""Pin and download upstream source only; never execute publisher training code."""
from pathlib import Path
import urllib.request,json,hashlib,concurrent.futures
R=Path(__file__).resolve().parent
MODEL='AbijahKaj/qwen3-4b-kicad-netlist'
DATA='AbijahKaj/kicad-netlist-sft-dataset'
def get(url):
 with urllib.request.urlopen(url,timeout=90) as f:return f.read()
def main():
 model=json.loads(get('https://huggingface.co/api/models/'+MODEL))
 commits=json.loads(get('https://huggingface.co/api/datasets/'+DATA+'/commits/main'))
 revision=model['sha']; tasks=[]
 for file in ['README.md','adapter_config.json','train.py','train_local.py','evaluate_model.py','erc_validator.py']:
  tasks.append((R/'upstream'/file,f'https://huggingface.co/{MODEL}/resolve/{revision}/{file}'))
 for rev in ['52ce8608c3c0fd2f1b6b68e93b8784b88bc92373','726e74c42bdd93ff1a5ee2c12079b808b7c61a1e']:
  tasks.append((R/'setup'/('dataset_'+rev+'.json'),'https://huggingface.co/api/datasets/'+DATA+'/revision/'+rev))
  tasks.append((R/'upstream'/('dataset_'+rev+'.md'),f'https://huggingface.co/datasets/{DATA}/resolve/{rev}/README.md'))
 def save(pair):
  p,u=pair;p.write_bytes(get(u));return {'path':str(p.relative_to(R)),'url':u,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:files=list(pool.map(save,tasks))
 (R/'setup/provenance.json').write_text(json.dumps({'model':MODEL,'revision':revision,'dataset':DATA,'dataset_commits':commits,'files':files},indent=2)+'\n')
 print(json.dumps({'model_revision':revision,'files':len(files)}))
if __name__=='__main__':main()
