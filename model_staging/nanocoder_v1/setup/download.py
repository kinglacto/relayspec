"""Download and verify the pinned NanoCoder adapter locally; no Turing access."""
from pathlib import Path
import concurrent.futures,hashlib,json,urllib.request
R=Path(__file__).resolve().parents[1]
REPO='usernamebetter/nanocoder-v1';REV='f078bfc2722bdb7bf644906cc7d81662ab3de9d2'
def main():
 info=json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true'))
 files=[x for x in info['siblings'] if x['rfilename']!='.gitattributes']
 def get(item):
  name=item['rfilename'];dst=R/'adapter'/name;dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_suffix(dst.suffix+'.part')
  with urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REV}/{name}?download=true',timeout=90) as src,tmp.open('wb') as out:
   while block:=src.read(1024*1024):out.write(block)
  content=tmp.read_bytes();digest=hashlib.sha256(content).hexdigest();lfs=item.get('lfs')
  if lfs:assert digest==lfs['sha256'],name
  elif item.get('blobId'):assert hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()==item['blobId'],name
  if item.get('size') is not None:assert len(content)==item['size'],name
  tmp.replace(dst);print('VERIFIED',name,len(content),flush=True)
  return {'file':name,'bytes':len(content),'sha256':digest,'publisher_lfs_sha256':lfs.get('sha256') if lfs else None,'publisher_git_blob':item.get('blobId')}
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(get,files))
 from safetensors import safe_open
 with safe_open(R/'adapter/adapter_model.safetensors',framework='pt',device='cpu') as f:
  keys=list(f.keys());assert len(keys)==504 and all('lora_A' in k or 'lora_B' in k for k in keys)
 config=json.loads((R/'adapter/adapter_config.json').read_text());assert config['peft_type']=='LORA' and config['r']==32 and config['lora_alpha']==32
 (R/'setup/manifest.json').write_text(json.dumps({'complete':True,'repo':REPO,'revision':REV,'files':records,'total_bytes':sum(x['bytes'] for x in records),'tensor_count':len(keys),'remote_transfer_started':False},indent=2)+'\n')
 print('DOWNLOAD_COMPLETE',sum(x['bytes'] for x in records),flush=True)
if __name__=='__main__':main()
