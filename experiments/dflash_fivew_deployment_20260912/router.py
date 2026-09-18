"""Sparse NumPy inference for an exported sklearn word-TFIDF softmax gate."""
from pathlib import Path
from collections import Counter
import re,json,numpy as np
TOKEN=re.compile(r'(?u)\b\w\w+\b')
class Router:
 def __init__(self,path):
  path=Path(path);self.vocab=json.loads((path/'vocabulary.json').read_text());z=np.load(path/'router.npz');self.W=z['W'];self.b=z['b'];self.idf=z['idf'];assert self.W.shape==(3,len(self.vocab))
 def predict(self,text):
  if not isinstance(text,str) or not text.strip():raise ValueError('A nonempty user request is required')
  words=TOKEN.findall(text.lower());terms=words+[' '.join(words[i:i+2]) for i in range(len(words)-1)]
  counts=Counter(self.vocab[t] for t in terms if t in self.vocab)
  if counts:
   ix=np.fromiter(counts.keys(),dtype=np.int64);tf=np.fromiter(counts.values(),dtype=np.float64);f=(1+np.log(tf))*self.idf[ix];f/=np.linalg.norm(f);logits=self.W[:,ix]@f+self.b
  else:logits=self.b.copy()
  p=np.exp(logits-logits.max());p/=p.sum();return int(p.argmax()),p.tolist()
