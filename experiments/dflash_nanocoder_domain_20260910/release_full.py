from common import *
for n in ['training','architectures','capture','generation']:
 d=json.loads((R/'validation'/f'{n}.json').read_text());assert d['passed'],n
assert json.loads((R/'setup/data_release.json').read_text())['passed']
x=json.loads((R/'setup/mixture_train.json').read_text());y=json.loads((R/'setup/mixture_eval.json').read_text());assert len(x)==4000 and len(y)==128
assert not ({r['prompt_sha256'] for r in x}&{r['prompt_sha256'] for r in y})
put(R/'validation/scale_release.json',{'passed':True,'source_sha256':{p.name:sha(p) for p in R.glob('*.py')},'data_sha256':{p.name:sha(p) for p in (R/'setup').glob('*_train.json')},'train_count_each':4000,'architectures':['fusion_r56','draft_r32'],'teacher':'active NanoCoder LoRA','max_gpus':4})
print('FULL_RELEASE_PASS')
