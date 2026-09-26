"""CPU tokenizer attribution, paired with full CPU/CUDA trace when requested.

These times measure tokenizer calls only: GPU→CPU sync/list conversion and proposal
padding/copies need separate trace attribution. They are NOT total bridge overhead.
"""
import time
from collections import defaultdict

def instrument_generator(module):
    """Add ranges around existing statements; leave the numerical code intact.

    These inclusive ranges include synchronization/shared proposal selection.
    They are not an exclusive-overhead estimate without timeline attribution.
    """
    text=module.text
    groups=[('bridge.prefix_roundtrip',
             '            text_prefix=target_tokenizer.decode(output_ids[0,:start+1].tolist(),skip_special_tokens=False,clean_up_tokenization_spaces=False)\n'
             '            source_anchor=source_tokenizer.encode(text_prefix,add_special_tokens=False)[-1]'),
            ('bridge.source_anchor_block',
             '            source_block=torch.full_like(block_output_ids,model.mask_token_id)\n'
             '            source_block[:,0]=source_anchor'),
            ('bridge.proposal_selection_and_roundtrip',
             '                    source_proposal=torch.argmax(draft_logits,dim=-1)[0].tolist()\n'
             '                    block_output_ids[:,1:]=torch.tensor([bridge.proposals(source_proposal,verify_size-1)],device=output_ids.device)')]
    for label,original in groups:
        assert text.count(original)==1, 'Pinned bridge structure changed: '+label
        indent=original[:len(original)-len(original.lstrip())]
        wrapped=indent+f'with torch.profiler.record_function({label!r}):\n'+'\n'.join('    '+line for line in original.splitlines())
        text=text.replace(original,wrapped)
    # torch.inference_mode decorates cross_generate; its wrapper globals belong
    # to PyTorch, not to the generated bridge function. Reuse the saved namespace.
    namespace=dict(module.namespace)
    exec(compile(text,'<expansion_bridge_ranges>','exec'),namespace)
    return namespace['cross_generate'],text

class TokenizerProfiler:
    def __init__(self):self.reset()
    def reset(self):self.seconds=defaultdict(float);self.calls=defaultdict(int)
    def result(self):return dict(seconds=dict(self.seconds),calls=dict(self.calls),scope='CPU encode/decode only; not total bridge latency')
    def wrap(self,tokenizer,label):
        owner=self
        class Proxy:
            def __getattr__(self,name):
                value=getattr(tokenizer,name)
                if name not in ['encode','decode','batch_decode','convert_ids_to_tokens']:return value
                def measured(*args,**kwargs):
                    import torch
                    key=label+'.'+name
                    with torch.profiler.record_function('bridge.tokenizer.'+key):
                        t=time.perf_counter()
                        try:return value(*args,**kwargs)
                        finally:owner.seconds[key]+=time.perf_counter()-t;owner.calls[key]+=1
                return measured
            def __call__(self,*args,**kwargs):
                t=time.perf_counter()
                try:return tokenizer(*args,**kwargs)
                finally:owner.seconds[label+'.call']+=time.perf_counter()-t;owner.calls[label+'.call']+=1
        return Proxy()
