from common import *
import numpy as np
parent=R.parent/'dflash_auf_followup_20260911';control=json.loads((parent/'results/body_summary.json').read_text());out={}
for d in ['math','kicad','nanocoder']:
 z=json.loads((R/'measurements'/f'{d}_perpendicular/mapped.json').read_text());assert z['complete'] and len(z['rows'])==128
 refs={x['group_id']:x for x in json.loads((R/'setup'/f'{d}_references.json').read_text())}
 for x in z['rows']:assert (x['output_ids'],x['finish_reason'])==(refs[x['group_id']]['output_ids'],refs[x['group_id']]['finish_reason'])
 sec=sum(x['seconds'] for x in z['rows']);n=sum(x['verification_iterations'] for x in z['rows']);acc=sum(x['accepted_draft_tokens'] for x in z['rows']);m=control['domains'][d]['metrics']
 out[d]={'seconds':sec,'tokens_per_second':sum(len(x['output_ids']) for x in z['rows'])/sec,'speedup_vs_native':m['native']['seconds']/sec,'speedup_vs_full_auf':m['mapper']['seconds']/sec,'acceptance_length_including_bonus':1+acc/n,'draft_only':acc/n,'inherited_training_seconds':m['mapper']['training_seconds'],'additional_training_seconds':0,'timing_scope':'Includes live auxiliary base teacher, paged KV and pre-RMS tokenwise perpendicular projection; causal diagnostic with additional model cost, not a deployable replacement at equal inference cost.'}
put(R/'results/perpendicular_summary.json',{'complete':True,'domains':out})
