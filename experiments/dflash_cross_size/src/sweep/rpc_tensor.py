"""JSON-safe, lossless BF16 transport; independent of vLLM tensor coercion."""
import base64,hashlib
import torch
SHAPE=(15,2560)
def encode(t):
 assert t.shape==SHAPE and t.dtype==torch.bfloat16
 raw=t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
 return {'dtype':'bfloat16','shape':list(SHAPE),'data_b64':base64.b64encode(raw).decode('ascii'),'sha256':hashlib.sha256(raw).hexdigest()}
def decode(obj):
 assert obj['dtype']=='bfloat16' and tuple(obj['shape'])==SHAPE
 raw=base64.b64decode(obj['data_b64'],validate=True)
 assert len(raw)==SHAPE[0]*SHAPE[1]*2
 assert hashlib.sha256(raw).hexdigest()==obj['sha256']
 t=torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).reshape(SHAPE)
 assert torch.isfinite(t).all()
 return t
