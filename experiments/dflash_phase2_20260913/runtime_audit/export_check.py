from pathlib import Path
import torch,json
from safetensors.torch import load_file
torch.set_num_threads(1)
r=Path(__file__).resolve().parents[1];out=[]
for loss in ['mse','auf','decay7']:
 p=r/'runs'/('T1_fivew_'+loss+'_n4096_a32');z=torch.load(p/'interface.pt',map_location='cpu',weights_only=True);w=z['maps'].float();f=z['fusion'].float();e=load_file(str(p/'export/overrides.safetensors'))['fc.weight'];idx=torch.tensor([0,127,1023,2559]);expected=torch.cat([a[idx]@b for a,b in zip(f.chunk(5,1),w)],1).to(e.dtype)
 summary=json.loads((p/'summary.json').read_text());manifest=json.loads((p/'export/export.json').read_text())
 out.append({'loss':loss,'map_shape':list(w.shape),'export_shape':list(e.shape),'sampled_export_rows_exact':bool(torch.equal(expected,e[idx])),'max_abs_export_row_error':float((expected.float()-e[idx].float()).abs().max()),'relative_frobenius_error':float((expected.float()-e[idx].float()).norm()/expected.float().norm()),'row_cosine_min':float(torch.nn.functional.cosine_similarity(expected.float(),e[idx].float(),dim=-1).min()),'differing_fraction':float((expected!=e[idx]).float().mean()),'source_draft':manifest['base_draft'],'embedding_head_model':manifest['embedding_head_model'],'updates':summary['updates'],'first_logged_loss':summary['history'][0]['loss'],'last_logged_loss':summary['history'][-1]['loss']})
(r/'runtime_audit/export_check.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
