"""Build explicit staged tasks; never submits a job or chooses a winning checkpoint."""
import argparse
from probes import put
p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
rows=[]
for domain in ('math','kicad','nanocoder'):
 def add(kind,stage=1,**kw):rows.append(dict(domain=domain,kind=kind,stage=stage,**kw))
 add('full');add('native')
 for kind in ('whole_rank','delta_rank'):
  for rank in (1,2):add(kind,rank=rank)
  for rank in (4,8,16,32,64,128,256,512,1024,2560):add(kind,stage='adaptive_only',rank=rank)
 for layer in range(5):add('leave_out',2,layer=layer)
 for kind in ('fusion_top','fusion_complement'):add(kind,2,rank=2,rank_selection='replace using calibration spectra')
 for hook in ('full','native','radial','perpendicular'):add('full',2,hook=hook)
 for kind in ('shift_top','shift_complement'):add(kind,3,rank=2,requires='aligned base/adapted calibration')
 add('reparameterized',3)
 for alpha in (0.,.5,1.,1.5,2.):add('strength',3,alpha=alpha,reuse_endpoint=alpha in (0.,1.))
 for source in ('math','kicad','nanocoder'):
  if source!=domain:add('full',3,source_bank=source,requires='identical frozen fusion hash and layer order')
put(a.out,{'status':'prepared, not launched','tasks':rows,'optional':'only_layer, activation-weighted SVD, additional matched training; no automatic launch'})
