"""Local tokenizer/config/weight checks before actual-target GPU probes."""
from common import *
from safetensors import safe_open
import torch

def tensor(root,key):
 idx=json.loads((root/'model.safetensors.index.json').read_text())
 with safe_open(root/idx['weight_map'][key],framework='pt') as f:return f.get_tensor(key)
def main():
 target=R/'target';a=json.loads((target/'tokenizer.json').read_text());b=json.loads((PAIR/'target/tokenizer.json').read_text());checks={}
 for key in ['model','pre_tokenizer','added_tokens']:
  checks['tokenizer_'+key+'_equal']=a[key]==b[key];assert checks['tokenizer_'+key+'_equal']
 cfg=json.loads((target/'config.json').read_text());assert cfg['model_type']=='qwen3' and cfg['hidden_size']==2560 and cfg['vocab_size']==151936 and cfg['num_hidden_layers']==36 and cfg['tie_word_embeddings'];assert not cfg.get('quantization_config')
 key='model.embed_tokens.weight';checks['embedding_exact_base']=torch.equal(tensor(target,key),tensor(PAIR/'target',key));assert checks['embedding_exact_base']
 key='model.layers.0.self_attn.q_proj.weight';x=tensor(target,key);y=tensor(PAIR/'target',key);checks['adapted_projection_differs']=not torch.equal(x,y);assert checks['adapted_projection_differs'];checks['sample_projection_relative_l2']=float((x.float()-y.float()).norm()/y.float().norm())
 put(R/'validation/compatibility.json',{'passed':True,'checks':checks,'target_revision':'d2764efc3d65f80b2e6f4c5dd4e996718fe912dc','format':'BF16 merged Qwen3-4B; no recoverable original adapter published','publisher_issues':['Only10k training examples','Reported HumanEval gain and MBPP regression','Published labels include padding; impact on released checkpoint not established','Original training exact data revision/selected row identities unavailable','Published script optimizer differs from model-card description'],'gate':'Actual target outputs and exact AR/spec agreement still required before scale'})
 print('COMPATIBILITY_PASS',checks,flush=True)
if __name__=='__main__':main()
