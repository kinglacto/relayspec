"""Explicit cross-tokenizer port of pinned upstream greedy DFlash generation.
Only proposal construction changes: Qwen anchor/embed/head, chunk retokenization.
Target verification, acceptance, KV rollback, stops and timing remain upstream.
This wrapper is custom, not an official DFlash tokenizer feature.
"""
from paths import *
import inspect,torch
sys.path.insert(0,str(ROOT/'experiments/dflash_transformers_20260912/upstream'))
from dflash import model as upstream
from experiments.handoff_transfer.cross.bridge import TextBridge
text=inspect.getsource(upstream.dflash_generate)
text=text.replace('def dflash_generate(', 'def cross_generate(').replace('    return_stats: bool = False,','    return_stats: bool = False,\n    source_tokenizer=None, target_tokenizer=None,')
text=text.replace('    _validate_sampling(temperature, top_p, top_k)','    assert temperature == 0, "Cross bridge is greedy-only"\n    bridge=TextBridge(source_tokenizer,target_tokenizer)\n    _validate_sampling(temperature, top_p, top_k)')
text=text.replace('            noise_embedding = _raw_input_embeddings(','''            text_prefix=target_tokenizer.decode(output_ids[0,:start+1].tolist(),skip_special_tokens=False,clean_up_tokenization_spaces=False)
            source_anchor=source_tokenizer.encode(text_prefix,add_special_tokens=False)[-1]
            source_block=torch.full_like(block_output_ids,model.mask_token_id)
            source_block[:,0]=source_anchor
            noise_embedding = _raw_input_embeddings(''').replace('                block_output_ids,\n                float(_draft_value','                source_block,\n                float(_draft_value')
text=text.replace('                    block_output_ids[:, 1:] = torch.argmax(draft_logits, dim=-1)', '''                    source_proposal=torch.argmax(draft_logits,dim=-1)[0].tolist()
                    block_output_ids[:,1:]=torch.tensor([bridge.proposals(source_proposal,verify_size-1)],device=output_ids.device)''')
assert text.count('source_proposal=torch.argmax')==1 and text.count('source_block,')==1, 'Pinned generator structure changed'
namespace=dict(vars(upstream));namespace['TextBridge']=TextBridge;exec(compile(text,__file__,'exec'),namespace);cross_generate=namespace['cross_generate']
