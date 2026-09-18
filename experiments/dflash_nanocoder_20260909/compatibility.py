from common import *
from safetensors import safe_open

def main():
 cfg=json.loads((R/'adapter/adapter_config.json').read_text());assert cfg['r']==32 and cfg['lora_alpha']==32 and cfg['peft_type']=='LORA' and not cfg['use_dora'] and not cfg['use_rslora'] and cfg['modules_to_save'] is None
 manifest=json.loads((R/'setup/adapter_manifest.json').read_text())
 for x in manifest['files']:assert sha(R/'adapter'/x['file'])==x['sha256']
 with safe_open(R/'adapter/adapter_model.safetensors',framework='pt') as f:
  keys=list(f.keys());assert len(keys)==504
  assert all('lora_A' in k or 'lora_B' in k for k in keys)
 put(R/'validation/compatibility.json',{'passed':True,'adapter_revision':manifest['revision'],'tensor_count':504,'publisher_hashes_verified':True,'base_difference':'Publisher trained against unsloth bitsandbytes4-bit Qwen3-4B; deployment here deliberately uses existing BF16 Qwen3-4B plus same adapter. Runtime/output checks required; no reproduction of publisher accuracy claimed.'})
if __name__=='__main__':main()
