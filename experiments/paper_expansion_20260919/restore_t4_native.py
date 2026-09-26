"""Restore the exact previously used target revision, verifying HF LFS hashes."""
import concurrent.futures,hashlib,json,time,urllib.request
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REPO='z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat'
REV='d3af30def9601abdd10810aba220d692f0e803f0'
DEST=ROOT/'model_staging/phase2_llama/llama8-draft'
def get_json(url):
    with urllib.request.urlopen(url,timeout=60) as r:return json.load(r)
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as s:
        for c in iter(lambda:s.read(8<<20),b''):h.update(c)
    return h.hexdigest()
def fetch(row):
    name=row['rfilename'];f=DEST/name;expected=row.get('lfs',{}).get('sha256')
    if f.exists():
        got=digest(f)
        if expected and got==expected:return dict(file=name,sha256=got,reused=True)
        if not expected:
            # Check exact pinned bytes before retaining an existing small file.
            with urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REV}/{name}',timeout=60) as r:content=r.read()
            assert hashlib.sha256(content).hexdigest()==got, 'Existing config differs; preserve and investigate'
            return dict(file=name,sha256=got,reused=True)
        raise RuntimeError('Existing weight hash differs; preserve and investigate: '+str(f))
    tmp=f.with_suffix(f.suffix+'.download');url=f'https://huggingface.co/{REPO}/resolve/{REV}/{name}'
    for attempt in range(3):
        try:
            h=hashlib.sha256();size=0
            with urllib.request.urlopen(url,timeout=120) as r,tmp.open('wb') as out:
                for chunk in iter(lambda:r.read(8<<20),b''):
                    out.write(chunk);h.update(chunk);size+=len(chunk)
            got=h.hexdigest()
            if expected:assert got==expected
            if row.get('size') is not None:assert size==row['size']
            tmp.replace(f);print('Restored',name,size,got,flush=True)
            return dict(file=name,bytes=size,sha256=got,reused=False)
        except Exception:
            if attempt==2:raise
            time.sleep(5)
metadata=get_json(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true')
assert metadata['sha']==REV
rows=[r for r in metadata['siblings'] if r['rfilename'].endswith(('.json','.safetensors','.model','.jinja')) and '/' not in r['rfilename']]
DEST.mkdir(parents=True,exist_ok=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:receipts=list(pool.map(fetch,rows))
assert digest(DEST/'model.safetensors')=='738b12235328a8f3323b69e7d56bb7847c70908481fb86a209d12ca9d6cc1f3c'
assert digest(DEST/'config.json')=='a995f9265c9627628e3205eec41273451c968c18b50af1735a2ec73d3e5b3fa2'
(HERE/'validation/t4_native_restore.json').write_text(json.dumps(dict(complete=True,repo=REPO,revision=REV,files=receipts),indent=2)+'\n')
print('Pinned target restored and checksummed',flush=True)
