import sys,json,unittest,base64
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from rpc_tensor import encode,decode
class TransportTests(unittest.TestCase):
 def test_json_roundtrip(self):
  torch.manual_seed(42)
  x=torch.randn(2560,15,dtype=torch.bfloat16).T
  y=decode(json.loads(json.dumps(encode(x))))
  self.assertTrue(torch.equal(x.view(torch.int16),y.view(torch.int16)))
 def test_corruption(self):
  obj=encode(torch.zeros(15,2560,dtype=torch.bfloat16));obj['sha256']='0'*64
  with self.assertRaises(AssertionError):decode(obj)
 def test_bad_contract(self):
  obj=encode(torch.zeros(15,2560,dtype=torch.bfloat16))
  for key,value in [('shape',[15,4096]),('dtype','float32'),('data_b64','AA==')]:
   bad={**obj,key:value}
   with self.assertRaises(AssertionError):decode(bad)
 def test_nonfinite(self):
  with self.assertRaises(AssertionError):decode(encode(torch.full((15,2560),float('nan'),dtype=torch.bfloat16)))
if __name__=='__main__':unittest.main()
