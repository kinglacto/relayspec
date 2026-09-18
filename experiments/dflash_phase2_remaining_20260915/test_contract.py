"""CPU regression checks for campaign scope, gate samples, counters and recipe."""
import unittest
from contract import *
from serving import subset,delta
class Contracts(unittest.TestCase):
 def test_matrix(self):
  m=matrix();self.assertEqual(len(m),80);self.assertEqual(len({tuple(sorted(x.items())) for x in m}),80)
  self.assertEqual({x['clients'] for x in m if x['pair']=='T1'},{1,8,16,32})
  self.assertEqual({x['clients'] for x in m if x['pair']!='T1'},{16})
  self.assertFalse(any(x['method']=='native' for x in m if x['pair']=='T3'))
 def test_gate_fills_client_slots(self):
  rows=[dict(id=str(i),input_ids=list(range(i+1))) for i in range(128)]
  for n in [1,8,16,32]:
   r=subset(rows,n);self.assertEqual(len(r),max(8,n));self.assertEqual(len({x['id'] for x in r}),len(r));self.assertEqual({x['cap'] for x in r},{1,16,64,2048})
 def test_counter_difference(self):
  self.assertEqual(delta(dict(num_drafts=5,num_accepted_tokens_per_pos=[4,2]),dict(num_drafts=9,num_accepted_tokens_per_pos=[7,3],num_spec_tokens=15)),dict(num_drafts=4,num_accepted_tokens_per_pos=[3,1]))
 def test_original_order(self):
  r=read(HERE/'prompts.json')['rows'];self.assertEqual(len(r),16384);self.assertEqual(len({x['id'] for x in r}),16384);self.assertTrue(all(x['messages'][0]['role']=='user' for x in r))
 def test_recipe(self):
  self.assertEqual(RECIPE['epochs']*RECIPE['examples']//RECIPE['global_batch'],6144)
  self.assertEqual(checkpoint('T1').name,'T1_mse25_n16384_e3_lr0.001')
if __name__=='__main__':unittest.main()
