"""Download the pinned actual quantized target locally and verify publisher hashes."""
from pathlib import Path
import hashlib,json,requests
R=Path(__file__).resolve().parent
j=json.loads((R/'setup/model_api.json').read_text())
p=R/'target/model.safetensors'
if not p.exists():
    tmp=p.with_suffix('.partial')
    with requests.get(f'https://huggingface.co/{j["id"]}/resolve/{j["sha"]}/model.safetensors',stream=True,timeout=(30,180)) as response:
        response.raise_for_status()
        with tmp.open('wb') as out:
            for chunk in response.iter_content(8*1024*1024):
                out.write(chunk)
    tmp.replace(p)
checks=[]
for line in (R/'target/SHA256SUMS').read_text().splitlines():
    if not line.strip():continue
    expected,name=line.split(maxsplit=1);name=name.lstrip('*').removeprefix('./')
    file=R/'target'/name
    assert file.is_relative_to(R/'target') and file.exists(),name
    h=hashlib.sha256()
    with file.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    assert h.hexdigest()==expected,name
    checks.append({'file':name,'sha256':expected,'bytes':file.stat().st_size})
(R/'setup/download_verified.json').write_text(json.dumps({'revision':j['sha'],'files':checks},indent=2)+'\n')
print('Download and publisher SHA256 verification complete',flush=True)
