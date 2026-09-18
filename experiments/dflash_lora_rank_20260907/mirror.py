"""Mirror final source and compact reports using project-relative archive entries."""
from common import *
import control as s
import subprocess,shlex

def main():
    paths=[BASE/'plan.md',BASE/'directory_structure.md',BASE/'research_operating_policy.md',BASE/'experiment_logs/2026-09-07_dflash_lora_rank.md']
    paths+=list(R.glob('*.py'))
    for folder,pattern in [('results','*'),('setup','*.json'),('validation','*.json')]:
        paths += [p for p in (R/folder).glob(pattern) if p.is_file()]
    paths += [R/'modules/full/fusion_svd2_from_r56/adapter_manifest.json']
    for tag in ['full','seed43','seed44']:
        paths += [R/f'modules/{tag}/fusion_svd2_from_r56/{name}' for name in ['factors.safetensors','summary.json']]
    names=sorted({str(p.relative_to(BASE)) for p in paths});assert all(not n.startswith('/') and '..' not in Path(n).parts for n in names)
    j=s.access()
    try:
        master='/home/'+s.c.USER+'/spec_decode'
        tar=subprocess.Popen(['tar','-cf','-','-C',str(BASE),*names],stdout=subprocess.PIPE)
        subprocess.run(['ssh',s.c.USER+'@turing.iiit.ac.in','mkdir -p '+shlex.quote(master)+' && tar -xf - -C '+shlex.quote(master)],stdin=tar.stdout,check=True);tar.wait();assert tar.returncode==0
        tar=subprocess.Popen(['tar','-cf','-','-C',str(BASE),*names],stdout=subprocess.PIPE)
        subprocess.run(['ssh',s.c.USER+'@turing.iiit.ac.in','ssh node12 '+shlex.quote('tar -xf - -C '+s.BASE)],stdin=tar.stdout,check=True);tar.wait();assert tar.returncode==0
        expected={str(p.relative_to(R)):sha(p) for p in [R/'results/summary.json',R/'results/global_token_audit.json']}
        got=json.loads(s.c.remote('from pathlib import Path\nimport hashlib,json\nprint(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in '+repr(list(expected))+'}))'))
        assert got==expected
    finally:s.c.ssh('scancel '+j)
    print('Mirrored',len(names),'files; summary/audit hashes agree',flush=True)
if __name__=='__main__':main()
