import unittest
from timing_matrix import timing_matrix
from aggregate_timing import compare_summaries,summarize_passes

class Timing(unittest.TestCase):
    def test_timing_boundary(self):
        import ast
        from common import HERE
        tree=ast.parse((HERE/'evaluate.py').read_text())
        loop=next(n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.target,ast.Tuple) and any(isinstance(x,ast.Name) and x.id=='j' for x in n.target.elts))
        def assigned(node,name):return isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets)
        start=next(i for i,n in enumerate(loop.body) if assigned(n,'start'))
        end=next(i for i,n in enumerate(loop.body) if assigned(n,'seconds'))
        assert next(i for i,n in enumerate(loop.body) if assigned(n,'input_tensor'))<start
        calls=[ast.unparse(n.func) for stmt in loop.body[start+1:end] for n in ast.walk(stmt) if isinstance(n,ast.Call)]
        self.assertEqual(calls,['generate','torch.cuda.synchronize'])
    def test_historical_import_preserves_metrics_and_rejects_wrong_cap(self):
        import tempfile,json
        from pathlib import Path
        from common import sha
        from import_timing_history import convert
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'native.json'
            p.write_text(json.dumps(dict(complete=True,cap=2048,temperature=0,rows=[
                dict(id=str(i),output_ids=[9],seconds=1,emitted_lengths=[1]) for i in range(128)])))
            m=dict(passed=True,manual_audit=True,provenance_evidence=['synthetic CPU test only'],
                input_ids_by_id={str(i):[i+10] for i in range(128)},stop_token_ids=[9],
                source_files=[dict(path=str(p),sha256=sha(p))],contract=dict(timing_pass=0,cap=2048,engine='transformers',method='native',
                    eval_sha='test',temperature=0,seed=0,sampling_seed_policy='test',top_p=1,top_k=0,
                    precision='bf16',attention='sdpa',versions={},artifact_sha256={},device_name='test',timer_contract='test'))
            result=convert(m);self.assertEqual(len(result['rows']),128);self.assertEqual(result['rows'][0]['seconds'],1)
            m['contract']['temperature']=1
            with self.assertRaises(AssertionError):convert(m)
            m['contract']['temperature']=0;m['manual_audit']=False
            with self.assertRaises(AssertionError):convert(m)

    def test_counts_and_control_sharing(self):
        m=timing_matrix();jobs=m['evaluations']
        self.assertEqual(len(jobs),446)
        self.assertEqual(len({j['id'] for j in jobs}),446)
        self.assertEqual(len(m['references']),34)
        controls=[j for j in jobs if j['stage']=='NATIVE_PRECURSOR']
        self.assertEqual(len(controls),68)
        for ref in m['references']:
            self.assertEqual({j['timing_pass'] for j in controls if j['reference_group']==ref['id']},{1,2})
        self.assertEqual(sum(j['stage']=='E5' for j in jobs),102)
        self.assertTrue(all(j['timing_pass']==0 for j in jobs if j['stage']=='E5'))
        self.assertEqual(sum(j['stage']=='E3' for j in jobs),36)
        self.assertEqual(sum(j['stage']=='ORIGINAL_REPEAT' for j in jobs),0)
        self.assertEqual(sum(j['stage']=='E2' for j in jobs),228)
        self.assertEqual(sum(j['stage']=='E4' for j in jobs),12)

    def test_mean_reference_not_mean_of_ratios(self):
        n=dict(mean_request_tps=20)
        m=dict(mean_request_tps=30,passes=[dict(mean_request_tps=x) for x in [27,30,33]])
        r=compare_summaries(m,n)
        self.assertAlmostEqual(r['speedup_vs_shared_native'],1.5)
        self.assertAlmostEqual(r['timing_sd_ratio_conditional_on_native_mean'],.15)

    def test_repeats_require_distinct_passes_and_matching_contracts(self):
        from common import ROOT
        c=dict(timing_pass=0,eval_sha='x',cap=2048,temperature=0,seed=0,top_p=1,top_k=0,
            precision='bf16',attention='sdpa',engine='transformers',versions={'torch':'x'},device_name='L40S',timer_contract='test',
            method='native',checkpoint_sha=None,case=dict(target='target',tokenizer='target'),
            artifact_sha256={str(ROOT/'target/model.safetensors'):'abc'})
        rows=[dict(id='a',input_ids=[1])]
        passes=[(dict(c,timing_pass=i),rows,dict(mean_request_tps=10+i)) for i in range(3)]
        self.assertEqual(summarize_passes(passes)['mean_request_tps'],11)
        with self.assertRaises(AssertionError):summarize_passes([passes[0]]*3)
        passes[2][0]['cap']=8192
        with self.assertRaises(AssertionError):summarize_passes(passes)

if __name__=='__main__':unittest.main()
