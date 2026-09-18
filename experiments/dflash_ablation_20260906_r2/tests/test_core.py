import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from specs import *
from modules import *
from sampling import check
from data import batches
class Tests(unittest.TestCase):
 def test_matrix(self):
  vs=reduced();self.assertEqual(len(vs),18);self.assertEqual(len({v.id for v in vs}),18);self.assertTrue(all(v.length==4096 and v.context for v in vs))
  for l in LENGTHS:
   v=Variant(l,embedding='linear',head='linear')
   self.assertEqual(len(screen(l)+order_screen(v)+sizes(v)+sizes(Variant(l))),28)
   self.assertEqual(Variant.parse(v.json()),v)
  self.assertEqual(len({m.id for v in screen(4096) for m in v.modules()}),12)
 def test_sampling(self):self.assertTrue(check()['passed'])
 def test_context_export(self):
  torch.manual_seed(0);f=torch.randn(4,12);n=torch.randn(4);x=torch.randn(9,18)
  for fusion in ['added','replacement']:
   for order in ORDERS:
    m=Context(f,n,ModuleSpec('C',4096,order=order,fusion=fusion),d8=6,d4=4,layers=3)
    fc,a=context_export(m);s=ContextServing(fusion,order,fc,a,layers=3)
    torch.testing.assert_close(m.frozen_norm(s(x)),m(x)[0],rtol=2e-5,atol=2e-5)
 def test_head_folding(self):
  h=torch.randn(8,4);u=torch.randn(30,6)
  for order in ORDERS:
   m=Projection(4,6,order);want=F.linear(m(h),u)
   actual=F.linear(rms(h) if order=='pre' else h,u@m.weight) if order!='post' else F.linear(rms(F.linear(h,m.weight)),u)
   torch.testing.assert_close(actual,want)
 def test_kl(self):
  x=torch.randn(7,23,requires_grad=True);y=torch.randn(7,23)
  torch.testing.assert_close(kl(x,x),torch.zeros(7),atol=1e-7,rtol=0)
  expected=torch.nn.functional.kl_div(F.log_softmax(x,dim=-1),F.softmax(y,dim=-1),reduction='none').sum(-1)
  torch.testing.assert_close(kl(x,y),expected);kl(x,y).sum().backward();self.assertTrue(torch.isfinite(x.grad).all())
 def test_equal_example_weight(self):
  items=[(i,torch.zeros(n,2),torch.ones(n,2)) for i,n in enumerate([3,11,2])]
  result=list(batches(iter(items),5,42));self.assertEqual(sum(len(x) for x,y,w in result),16)
  self.assertAlmostEqual(sum(float(w.sum()) for x,y,w in result),3,places=6)
 def test_only_adapters_train(self):
  m=Context(torch.randn(4,12),torch.ones(4),ModuleSpec('C',4096),d8=6,d4=4,layers=3)
  loss=m.loss(torch.randn(5,18),torch.randn(5,12)).mean();loss.backward()
  self.assertIsNone(m.fusion.grad);self.assertIsNone(m.norm.grad)
  self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
if __name__=='__main__':unittest.main()
