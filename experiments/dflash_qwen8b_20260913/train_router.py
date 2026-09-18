"""Frozen experts; train only a supervised request-level top1 gate."""
from pathlib import Path
import json,time,hashlib,joblib,sklearn,numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'dflash_portable_deployment_20260913'))
from router import Router
R=Path(__file__).resolve().parent/'router'
rows=json.loads((R/'data/train.json').read_text());evaluations=json.loads((R/'setup/eval.json').read_text())
def fit(rows,folder):
 folder.mkdir(parents=True,exist_ok=True);v=TfidfVectorizer(ngram_range=(1,2),max_features=32768,min_df=2,sublinear_tf=True,dtype=np.float64)
 start=time.perf_counter();X=v.fit_transform([r['text'] for r in rows]);model=LogisticRegression(C=1.,max_iter=300,solver='lbfgs',tol=1e-6,random_state=42);model.fit(X,[r['label'] for r in rows]);seconds=time.perf_counter()-start
 assert (model.n_iter_<300).all(),'Fit did not converge within fixed limit'
 np.savez_compressed(folder/'router.npz',W=model.coef_,b=model.intercept_,idf=v.idf_);(folder/'vocabulary.json').write_text(json.dumps({k:int(i) for k,i in v.vocabulary_.items()})+'\n');joblib.dump({'vectorizer':v,'model':model},folder/'sklearn.joblib')
 return v,model,seconds
# Bounded canonical/export parity and malformed-input gate before the full fit.
small=[r for d in range(2) for r in [x for x in rows if x['label']==d][:12]]
v,m,_=fit(small,R/'validation/small_fit');fast=Router(R/'validation/small_fit')
cases=[r['text'] for r in small]+['雪 ❄️','x','Write NanoCoder code to parse a KiCad netlist.','A resistor costs 2 dollars. What do five cost?']
err=max(float(np.max(np.abs(m.predict_proba(v.transform([s]))[0]-fast.predict(s)[1]))) for s in cases);assert err<1e-10,err
for invalid in ['', '   ',None,123]:
 try:fast.predict(invalid)
 except ValueError:pass
 else:raise AssertionError('Invalid input accepted')
(R/'validation/router_gate.json').write_text(json.dumps({'passed':True,'cases':len(cases),'max_probability_error':err,'invalid_inputs_rejected':4,'contract':'sklearn default word analyzer, lowercase, word1/2grams, sublinear TF, smoothed IDF, L2 normalization'},indent=2)+'\n')
v,m,seconds=fit(rows,R/'modules');fast=Router(R/'modules');texts=[r['text'] for r in rows+evaluations];expected=m.predict_proba(v.transform(texts));start=time.perf_counter();actual=np.array([fast.predict(s)[1] for s in texts]);inference=time.perf_counter()-start;error=float(np.max(np.abs(expected-actual)));assert error<1e-10
pred=actual[len(rows):].argmax(1);confusion=np.zeros((2,2),dtype=int);out=[]
for r,p,probs in zip(evaluations,pred,actual[len(rows):]):
 confusion[r['label'],p]+=1;out.append({'group_id':r['group_id'],'gold':r['label'],'selected':int(p),'probabilities':probs.tolist(),'correct':bool(p==r['label'])})
summary={'passed':True,'training_seconds_cpu':seconds,'training_examples':len(rows),'evaluation_examples':len(evaluations),'accuracy':float(np.trace(confusion)/len(evaluations)),'confusion_matrix':confusion.tolist(),'optimizer_iterations':m.n_iter_.tolist(),'parameters':int(m.coef_.size+m.intercept_.size),'features':len(v.vocabulary_),'sklearn_version':sklearn.__version__,'export_max_probability_error':error,'export_parity_examples':len(texts),'bulk_inference_seconds_cpu':inference,'router_rows':out,'model_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (R/'modules').iterdir()}}
(R/'results/router.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='router_rows'},indent=2))
