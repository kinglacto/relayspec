from model import *
def main(kind,rank):
 As=[];Bs=[]
 for domain in ['math','kicad']:
  if kind=='fusion':
   f=load_file(R/'setup'/f'{domain}_fusion_r2.safetensors');As.append(f['A'][None]);Bs.append(f['B'][None])
  else:
   s=torch.load(R/'modules'/f'{domain}_s42'/f'maps_r{rank}'/'final.pt',weights_only=True,map_location='cpu');w=load_file(PAIR/'draft/model.safetensors')['fc.weight'].float();As.append(torch.stack([s[f'fc.A.{i}'] for i in range(5)]));Bs.append(torch.stack([w[:,i*2560:(i+1)*2560]@s[f'fc.B.{i}'] for i in range(5)]))
 bank={'A':torch.stack(As),'B':torch.stack(Bs),'residual':kind=='fusion','domains':['math','kicad'],'source_kind':kind,'source_rank':2 if kind=='fusion' else rank}
 torch.save(bank,R/'setup'/f'{kind}_bank.pt');print('BANK',kind,bank['A'].shape,bank['B'].shape,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--kind',choices=['fusion','maps'],required=True);p.add_argument('--rank',type=int,default=30);a=p.parse_args();main(a.kind,a.rank)
