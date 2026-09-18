from model import *
def main():
 torch.manual_seed(42);cov=[torch.zeros(2560,2560,device='cuda') for _ in range(5)];n=0;ids=[]
 for path in sorted((PREV/'features/full').glob('*.pt')):
  if DOMAIN=='math':
   meta=json.loads(path.with_suffix('.json').read_text());assert sha(path)==meta['sha256'],'Transferred math cache checksum mismatch'
  s=torch.load(path,weights_only=True,mmap=True)
  for row,h in zip(s['rows'],s['features']):
   p=len(row['prompt_token_ids']);L=len(row['full_ids']);assert h.shape==(L,12800)
   ix=torch.tensor([p,(p+L-1)//2,L-1]);x=h[ix].cuda().float();ids.append(row['group_id']);n+=len(ix)
   for i in range(5):z=x[:,i*2560:(i+1)*2560];cov[i].add_(z.T@z)
 assert len(ids)==4096 and len(set(ids))==4096
 bases=[];energy=[]
 torch.backends.cuda.matmul.allow_tf32=False
 for c in cov:
  val,vec=torch.linalg.eigh(c/n);bases.append(vec[:,-112:].flip(1).cpu());energy.append({str(k):float(val[-k:].sum()/val.sum()) for k in [2,30,56,112]})
 torch.save({'basis':bases,'positions':n,'ids':ids,'uncentered':True,'domain':DOMAIN},R/'setup'/f'{DOMAIN}_pca.pt')
 put(R/'validation'/f'{DOMAIN}_basis.json',{'passed':True,'count':4096,'positions':n,'retained_input_energy':energy,'method':'three deterministic response positions per training example; uncentered second moment eigenvectors; no eval input'})
 print('BASIS',DOMAIN,energy,flush=True)
if __name__=='__main__':main()
