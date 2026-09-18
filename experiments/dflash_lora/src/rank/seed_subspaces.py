"""Reproducibility of the learned two-dimensional update across training seeds."""
from common import *
import control as s
import subprocess,shlex,tarfile,io
import numpy as np
from safetensors.numpy import load_file

def fetch():
    paths=[f'modules/{tag}/fusion_svd2_from_r56/factors.safetensors' for tag in ['full','seed43','seed44']]
    j=s.access()
    try:
        cmd='cd '+shlex.quote(s.REMOTE)+' && tar -cf - '+shlex.join(paths)
        blob=subprocess.check_output(['ssh',s.c.USER+'@turing.iiit.ac.in','ssh node12 '+shlex.quote(cmd)])
    finally:s.c.ssh('scancel '+j)
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:') as tar:
        assert sorted(x.name for x in tar.getmembers())==sorted(paths)
        for m in tar.getmembers():
            assert m.isfile();p=R/m.name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(tar.extractfile(m).read())
    return paths

def compare(x,y):
    b,a=x['B'].astype(np.float64),x['A'].astype(np.float64);d,c=y['B'].astype(np.float64),y['A'].astype(np.float64)
    qb=np.linalg.qr(b)[0];qd=np.linalg.qr(d)[0];qa=np.linalg.qr(a.T)[0];qc=np.linalg.qr(c.T)[0]
    left=np.clip(np.linalg.svd(qb.T@qd,compute_uv=False),0,1);right=np.clip(np.linalg.svd(qa.T@qc,compute_uv=False),0,1)
    inner=float(np.sum((b.T@d)*(a@c.T)))
    nx=float(np.sum((b.T@b)*(a@a.T)));ny=float(np.sum((d.T@d)*(c@c.T)))
    return {'left_principal_cosines':left.tolist(),'right_principal_cosines':right.tolist(),'compressed_update_cosine':inner/np.sqrt(nx*ny)}

def main():
    x={'B':np.eye(4)[:,:2],'A':np.eye(4)[:2]};y={'B':np.eye(4)[:,2:],'A':np.eye(4)[2:]}
    assert np.allclose(compare(x,x)['left_principal_cosines'],[1,1]) and np.allclose(compare(x,y)['right_principal_cosines'],[0,0])
    assert abs(compare(x,x)['compressed_update_cosine']-1)<1e-12
    paths=fetch();data=[load_file(str(R/p)) for p in paths];out={}
    for i in range(3):
        for j in range(i+1,3):out[f'{[42,43,44][i]}_{[42,43,44][j]}']=compare(data[i],data[j])
    put(R/'results/seed_subspaces.json',{'comparisons':out,'factor_sha256':{p:sha(R/p) for p in paths},'validation':'Known identical and orthogonal subspaces and identical-update cosine verified. CPU float64 calculation.','interpretation':'Compares the rank2-compressed updates, not a proof of globally unique solutions or generalization across target adapters.'})
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
