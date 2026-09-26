"""Meaningful CPU-only checks. Does not import or execute any GPU worker."""
import unittest
from matrix import matrix
from common import execution_guard
from aggregate import metrics,vllm_metrics

class Contracts(unittest.TestCase):
    def test_cache_reuse_identity_and_shape(self):
        import copy,torch
        from audit_cache_reuse import dense_record
        from common import digest
        row=dict(group_id='a',prompt_token_ids=[1],output_ids=[2,3],full_ids=[1,2,3])
        item=dict(id='a',length=3,prompt_hash=digest([1]))
        h=torch.zeros(3,4,dtype=torch.bfloat16)
        dense_record(row,h,item,[1],4,torch)
        for key,value in [('group_id','b'),('prompt_token_ids',[9]),('output_ids',[2,4])]:
            bad=copy.deepcopy(row);bad[key]=value
            with self.assertRaises(AssertionError):dense_record(bad,h,item,[1],4,torch)
        for tensor in [h.float(),torch.zeros(2,4,dtype=torch.bfloat16),torch.zeros(3,5,dtype=torch.bfloat16)]:
            with self.assertRaises(AssertionError):dense_record(row,tensor,item,[1],4,torch)
        for key,value in [('length',2),('prompt_hash','wrong')]:
            bad=dict(item);bad[key]=value
            with self.assertRaises(AssertionError):dense_record(row,h,bad,[1],4,torch)

    def test_counts_and_completed_exclusion(self):
        m=matrix()
        self.assertEqual(len(m['fits']),40)
        self.assertEqual(len({r['id'] for r in m['fits']}),40)
        self.assertEqual(len(m['evaluations']),218)
        self.assertEqual(sum(e['stage']=='E2' for e in m['evaluations']),92)
        self.assertEqual(sum(e['stage']=='E5' for e in m['evaluations']),102)
        self.assertFalse(any(e['stage']=='E1' for e in m['evaluations']))
        self.assertEqual({f['subset_seed'] for f in m['fits']},{43,44})
        self.assertEqual({f['init_seed'] for f in m['fits']},{42})

    def test_pause(self):
        with self.assertRaisesRegex(RuntimeError,'paused'):
            execution_guard()

    def test_small_pool_removes_fits_and_dependent_evals(self):
        m=matrix(dict(scopes=[dict(scope='4b_math',eligible_unique=4096),
                             dict(scope='cross_shared',eligible_unique=16384)]))
        self.assertEqual(len(m['fits']),24)
        self.assertFalse(any(f['family']=='cross' for f in m['fits']))
        self.assertFalse(any(f.get('size')=='4b' and f.get('domain')=='math' for f in m['fits']))
        self.assertEqual(sum(e['stage']=='E4' for e in m['evaluations']),4)
        # Long-output checks of existing canonical checkpoints are still meaningful.
        self.assertEqual(sum(e['stage']=='E5' for e in m['evaluations']),102)

    def test_mean_tps_is_not_pooled_tps(self):
        rows=[dict(seconds=1,output_ids=[0]*10,acceptance_lengths=[3,6],finish_reason='stop'),
              dict(seconds=10,output_ids=[0]*20,acceptance_lengths=[9,10],finish_reason='length')]
        m=metrics(rows)
        self.assertEqual(m['mean_request_tps'],6)
        self.assertAlmostEqual(m['pooled_tps'],30/11)
        self.assertEqual(m['average_acceptance'],7)
        self.assertEqual(m['cap_hit_fraction'],.5)

    def test_vllm_window_accounting(self):
        rows=[dict(id='a',seconds=1,output_ids=[0]*10,finish_reason='stop'),
              dict(id='b',seconds=2,output_ids=[0]*12,finish_reason='length')]
        windows=[dict(prompt_ids=['a'],before=dict(num_drafts=10,num_accepted_tokens=30),after=dict(num_drafts=12,num_accepted_tokens=38)),
                 dict(prompt_ids=['b'],before=dict(num_drafts=40,num_accepted_tokens=60),after=dict(num_drafts=43,num_accepted_tokens=69))]
        got=vllm_metrics(rows,windows,'mapped')
        self.assertEqual(got['verification_steps'],5)
        self.assertEqual(got['accepted_draft_tokens'],17)
        self.assertEqual(got['average_acceptance'],4.4)
        with self.assertRaises(AssertionError):vllm_metrics(rows,windows[:1],'mapped')
        with self.assertRaises(AssertionError):vllm_metrics(rows,windows+windows[:1],'mapped')

    def test_tokenizer_attribution_is_not_total_bridge_cost(self):
        from aggregate import tokenizer_metrics
        rows=[dict(seconds=1.,output_ids=[0]*10,tokenizer_cpu=dict(seconds={'target.decode':.1},calls={'target.decode':2})),
              dict(seconds=2.,output_ids=[0]*20,tokenizer_cpu=dict(seconds={'target.decode':.2,'source.encode':.15},calls={'target.decode':4,'source.encode':3}))]
        got=tokenizer_metrics(rows)
        self.assertAlmostEqual(got['total_seconds'],.45)
        self.assertAlmostEqual(got['mean_ms_per_request'],225)
        self.assertAlmostEqual(got['ms_per_output_token'],15)
        self.assertAlmostEqual(got['by_call']['target.decode']['mean_ms_per_call'],50)
        self.assertIn('excludes GPU',got['scope'])
        with self.assertRaises(AssertionError):tokenizer_metrics(rows+[dict(seconds=1,output_ids=[])])

    def test_binding_preserves_selected_questions(self):
        from bind_selected import choose_records
        selection=dict(rows=[dict(group_id='b'),dict(group_id='a')],examples=2,pool_unique=3,new_vs_original=1)
        old={'a':dict(id='a',path='old')};new={'b':dict(id='b',path='new')}
        self.assertEqual([r['id'] for r in choose_records(selection,old,new)],['b','a'])
        with self.assertRaisesRegex(ValueError,'no substitution'):
            choose_records(selection,old,{'c':dict(id='c',path='cached_but_not_selected')})

    def test_weighted_solver_against_lstsq(self):
        import torch
        from regression import solve_stats
        g=torch.Generator().manual_seed(9)
        x=torch.randn(31,4,generator=g,dtype=torch.float64)
        y=torch.randn(31,3,generator=g,dtype=torch.float64)
        record_lengths=torch.tensor([7.]*7+[24.]*24,dtype=torch.float64)
        w=1/(record_lengths*(y.square().sum(-1)+1e-6))
        got,info=solve_stats(x.T@(x*w[:,None]),y.T@(x*w[:,None]),1e-12)
        expected=torch.linalg.lstsq(x*w.sqrt()[:,None],y*w.sqrt()[:,None]).solution.T
        self.assertTrue(torch.allclose(got,expected,atol=1e-10,rtol=1e-10))
        self.assertEqual(info['rank'],4)

    def test_rank_deficient_solver(self):
        import torch
        from regression import solve_stats
        x=torch.tensor([[1.,2.,2.],[2.,3.,3.],[4.,5.,5.],[6.,7.,7.]],dtype=torch.float64)
        y=torch.arange(8,dtype=torch.float64).reshape(4,2)
        got,info=solve_stats(x.T@x,y.T@x,1e-10)
        expected=torch.linalg.lstsq(x,y,driver='gelsd').solution.T
        self.assertEqual(info['rank'],2)
        self.assertTrue(torch.allclose(got,expected,atol=1e-9,rtol=1e-9))

    def test_pinned_sampler_distribution_and_boundaries(self):
        """Actual pinned sampler functions, executed on CPU without model loads."""
        import ast
        import torch
        from common import ROOT
        path=ROOT/'experiments/dflash_transformers_20260912/upstream/dflash/model.py'
        names={'_sampling_probs','_sample_probs','_validate_sampling','sample','_rejection_sample'}
        tree=ast.parse(path.read_text())
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        self.assertEqual({n.name for n in nodes},names)
        ns={'torch':torch}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
        logits=torch.tensor([[[0.,1.,2.]]])
        self.assertEqual(ns['sample'](logits,0.).item(),2)
        self.assertEqual(ns['_sampling_probs'](logits,1.,1.,1).tolist(),[[[0.,0.,1.]]])
        for args in [(-1.,1.,0),(1.,0.,0),(1.,1.1,0),(1.,1.,-1)]:
            with self.assertRaises(ValueError):ns['sample'](logits,*args)
        # Reject a disjoint-support proposal; correction must recover target support.
        p=torch.tensor([[[0.,1.,0.],[0.,0.,1.]]]);q=torch.tensor([[[1.,0.,0.]]])
        accepted,bonus=ns['_rejection_sample'](torch.tensor([[0]]),p,q)
        self.assertEqual((accepted,bonus.item()),(0,1))
        p=torch.tensor([[[1.,0.,0.],[0.,0.,1.]]])
        accepted,bonus=ns['_rejection_sample'](torch.tensor([[0]]),p,q)
        self.assertEqual((accepted,bonus.item()),(1,2))
        # A deliberately mismatched proposal must still produce target-distributed
        # first emitted tokens. Dense and sparse proposal representations are tested.
        torch.manual_seed(987)
        target=torch.tensor([.15,.55,.30]);proposal=torch.tensor([.7,.2,.1])
        for sparse in [False,True]:
            counts=torch.zeros(3);n=6000
            for _ in range(n):
                token=torch.multinomial(proposal,1).reshape(1,1)
                indices=torch.tensor([[[2,0,1]]]) if sparse else None
                probs=proposal[[2,0,1]] if sparse else proposal
                accepted,bonus=ns['_rejection_sample'](token,target.repeat(1,2,1),probs.reshape(1,1,3),indices)
                emitted=token.item() if accepted else bonus.item()
                counts[emitted]+=1
            tolerance=6*torch.sqrt(target*(1-target)/n)+1/n
            self.assertTrue(torch.all((counts/n-target).abs()<tolerance),(sparse,counts.tolist()))

    def test_historical_auf_support_and_gradients(self):
        """Exercise the actual custom AUF function, including first failure/padding."""
        import importlib.util
        import torch
        from types import SimpleNamespace
        from common import ROOT
        src=ROOT/'experiments/dflash_auf32_20260912/objectives.py'
        spec=importlib.util.spec_from_file_location('tested_auf',src)
        objective=importlib.util.module_from_spec(spec);spec.loader.exec_module(objective)
        # Only the upstream result container is replaced; numerical code is unchanged.
        objective.DFlashObjectiveTerms=SimpleNamespace
        class Selector:
            @staticmethod
            def zeros(value):
                return SimpleNamespace(**{k:value.new_zeros(()) for k in
                    ['ce_num','probability_num','correct_num','weight_den','covered_num']})
        objective.SelectorTerms=Selector
        model=SimpleNamespace(lm_head=torch.nn.Identity(),draft_model=SimpleNamespace(),
                              lk_loss_type='ce',_selector_objective_enabled=False)
        for predictions,valid,expected in [
            ([0,0,1,0,0],[0,1,1,1,1],[0,1,1,0,0]),
            ([0,1,0,0,0],[0,1,1,1,1],[0,1,0,0,0]),
            ([1,0,0,0,0],[0,1,1,1,1],[0,1,1,1,1]),
            ([0,0,0,1,1],[0,1,1,0,0],[0,1,1,0,0]),
            ([1,1,1,1,1],[0,0,0,0,0],[0,0,0,0,0]),
        ]:
            logits=torch.tensor([[3.,0.] if v==0 else [0.,3.] for v in predictions],
                                requires_grad=True).reshape(1,1,5,2)
            logits.retain_grad();labels=torch.zeros((1,1,5),dtype=torch.long)
            weights=torch.tensor(valid,dtype=torch.float32).reshape_as(labels)
            got=objective._dflash_objective_chunk_terms(model,logits,labels,weights,labels)
            ce=torch.nn.functional.cross_entropy(logits.flatten(0,2),labels.flatten(),reduction='none')
            self.assertTrue(torch.allclose(got.ce_loss_num,(ce*torch.tensor(expected)).sum()))
            self.assertEqual(float(got.loss_den),sum(expected))
            got.ce_loss_num.backward()
            active=logits.grad.abs().sum(-1).flatten()>0
            self.assertEqual(active.tolist(),[bool(v) for v in expected])

if __name__=='__main__':unittest.main()
