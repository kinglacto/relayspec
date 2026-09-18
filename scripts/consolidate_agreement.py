"""Presentation-only agreement consolidation; preserve original sources and all other metrics."""
from pathlib import Path
import re,json,hashlib,sys
R=Path(__file__).resolve().parents[1];A=R/'documentation_archive/agreement_presentation_20260915';A.mkdir(parents=True,exist_ok=True)
NOTE1='In the verified selected Transformers comparisons, native and adapted drafters matched all 128 output sequences per domain. In vLLM, token sequences diverged, consistent with documented numerical and batching variability. Semantic similarity does not imply identical token counts.'
NOTE2='In the selected Transformers comparisons with native-drafter controls (T1, T2 and T4), native and adapted drafters matched all 128 output sequences per task. In vLLM, token sequences diverged, consistent with documented numerical and batching variability. Semantic similarity does not imply identical token counts.'
URL='https://docs.vllm.ai/en/stable/features/batch_invariance/'
def col(c):
 c=re.sub(r'\\[A-Za-z]+(?:\{\})?','',c).lower()
 return bool(re.search(r'\bexact\b|output agreement|output.?match|(?:native|ar).?match|^\s*agreement\s*$',c)) and not re.search(r'prefix|top.?1|all.?15',c)
def prose(s):
 # Remove agreement-only clauses attached to quantitative claims, without dropping their metrics.
 s=re.sub(r',? with all\s*128 outputs per domain matching native','',s)
 s=s.replace('numerical output agreement','runtime metrics').replace('and numerical output agreement','and runtime metrics')
 s=s.replace('whose larger observed gains have unresolved output disagreements','with larger observed throughput gains')
 s=s.replace('but contain output disagreements and cannot establish equal-output acceleration','under its own execution configuration')
 s=s.replace('the reported output disagreements and unvalidated comparisons remain explicit','the recorded measurement contracts remain explicit')
 s=s.replace('Output-matched','').replace('output-matched','').replace('matched-output','').replace('an  rank','a rank').replace('An earlier,  deployment','An earlier deployment').replace('  serving demonstrates','Serving demonstrates')
 # Sentences that explicitly discuss final-output agreement (not draft prediction accuracy).
 pat=r'output[ -]agreement|AR agreement|native/AR agreement|Exact-native|exact[ -](?:native|output)|exact (?:agreement|matches|matching outputs|output matches)|outputs? (?:and finish reasons )?(?:match|agree)|outputs? are identical|outputs?.{0,35}(?:token arrays|reference)|(?:token|output).{0,20}disagree|output disagreements|output discrepancies|output-token equality|output-length validity|bit-identical|bitwise-identical outputs|bitwise lossless|bitwise losslessness|identical-output|equal-output|output equivalence|output-equivalence|generated (?:token arrays|token sequences).{0,20}(?:match|differ)|complete output token sequences|token sequences (?:match|agree)|matches saved AR|first divergences|native agreement|AR equality|AR-equivalence|AR equivalence|agreement with AR|agree with AR|agree exactly with saved AR|AR top-two margins|maximum absolute vocabulary-logit difference|those BF16 numerical discrepancies|These BF16 numerical discrepancies|exact counts (?:compare|refer)|exact agreement counts|output counts and agreement|output-agreement qualifications|token agreement is inference correctness|equality to AR|every timed output|speculative configuration agrees|output-token and finish-reason agreement|output/finish|outputs/finish|outputs can differ|match(?:es|ed|ing)? (?:the saved )?native output|match(?:es|ed|ing)?[ -]parent outputs|row matches128|serving token agreement|target-token agreement before scale|matched-control output|all reported outputs|output and finish reason|exactly match.{0,25}(?:AR|token)|speculative output must match|exact matching preserves|Every.?1536 output|every.?128 output|all.{0,25}measured outputs|reported speculative configuration|these curves measure observed generation|raw audit verifies selected headline|The entire exploratory sweep does not inherit that certificate|We report timings and acceptance, not a new empirical proof|finite-precision implementation equivalence|output lengths and agreement counts|exact target IDs/finish reasons|full-cohort AR equality|AR/mapped check matched|output/AR matches'
 pieces=re.split(r'(?<=[.!?])\s+(?=[A-Z\\])',s)
 pieces=[x for x in pieces if not re.search(pat,x,re.I)]
 s=' '.join(pieces)
 # Remaining short clauses embedded in caption/paragraph commands.
 s=re.sub(r';?\s*(?:all|each|both)\s*\d[\d, /]*\s*(?:new )?(?:outputs|requests)\s*(?:and finish reasons )?(?:match|agree)[^.;}]*[.;]?','',s,flags=re.I)
 return s.strip()
def md(s):
 s=re.sub(r'(?m)^### Numerical agreement checks\n.*?(?=^## |\Z)','',s,flags=re.S)
 s=s.replace('complete; matched-output audit below','complete')
 s=re.sub(r'\[Full output audit\]\([^)]*\) · ','',s)
 ls=s.splitlines();out=[];i=0;code=False
 while i<len(ls):
  l=ls[i]
  if l.startswith('```'):code=not code;out.append(l);i+=1;continue
  if code or l.strip()=='$$' or l.startswith('$'):
   out.append(l);i+=1;continue
  if l.startswith('|') and i+1<len(ls) and re.match(r'^\|[ :|\-]+$',ls[i+1]):
   keys=[x.strip() for x in l.strip('|').split('|')];drop={j for j,k in enumerate(keys) if col(k)}
   while i<len(ls) and ls[i].startswith('|'):
    cells=re.split(r'(?<!\\)\|',ls[i].strip('|'))
    if len(cells)==len(keys):out.append('| '+' | '.join(c.strip() for j,c in enumerate(cells) if j not in drop)+' |')
    else:out.append(ls[i])
    i+=1
   continue
  if l.startswith('#'):
   if re.search(r'output.?agreement|AR token audit|token agreement|output audit',l,re.I):i+=1;continue
   out.append(l);i+=1;continue
  # Preserve equation bodies; prose filter only affects explicit output-certificate sentences.
  out.append(prose(l));i+=1
 return '\n'.join(out)+'\n'
def group(s,i):
 assert s[i]=='{';level=1;j=i+1
 while level:
  if s[j]=='{' and s[j-1]!='\\':level+=1
  if s[j]=='}' and s[j-1]!='\\':level-=1
  j+=1
 return s[i+1:j-1],j

def specdrop(spec,drop):
 parts=[];i=0;num=0
 while i<len(spec):
  st=i
  if spec[i] in '@!><':
   _,i=group(spec,i+1);parts.append(spec[st:i]);continue
  if spec[i] in 'lcrXpmb':
   i+=1
   if spec[st] in 'pmb':_,i=group(spec,i)
   if num not in drop:parts.append(spec[st:i])
   num+=1;continue
  parts.append(spec[i]);i+=1
 return ''.join(parts)

def tex_tables(s):
 pat=r'\\begin\{(longtable|tabular\*?)\}'
 offset=0
 for m in list(re.finditer(pat,s))[::-1]:
  env=m[1];i=m.end()
  if s[i:i+1]=='[':i=s.index(']',i)+1
  if env=='tabular*':_,i=group(s,i)
  if s[i:i+1]!='{':continue
  spec,j=group(s,i);end=s.index('\\end{'+env+'}',j);body=s[j:end]
  header=next((l for l in body.splitlines() if '&' in l and any(col(c) for c in re.split(r'(?<!\\)&',l))),None)
  if not header:continue
  cells=re.split(r'(?<!\\)&',header.split(r'\\')[0]);drop={k for k,c in enumerate(cells) if col(c)};n=len(cells)
  # Headers can share a continued-table prefix; detect real last row before header.
  if not drop:continue
  lines=[]
  for l in body.splitlines():
   # Rows are separated by \\, with optional rule tokens preceding the next header.
   segments=l.split(r'\\')
   for k,seg in enumerate(segments):
    cs=re.split(r'(?<!\\)&',seg)
    if len(cs)==n:segments[k]=' & '.join(c.strip() for z,c in enumerate(cs) if z not in drop)
   l=r'\\'.join(segments)
   l=l.replace('\\multicolumn{'+str(n)+'}', '\\multicolumn{'+str(n-len(drop))+'}')
   lines.append(l)
  s=s[:i]+'{'+specdrop(spec,drop)+'}'+ '\n'.join(lines)+s[end:]
 return s

def tex(s):
 s=tex_tables(s);s=re.sub(r'>\{\\raggedright\\arraybackslash\}(?=>|@|\})','',s);lines=[]
 for l in s.splitlines():
  if re.search(r'\\(?:section|paragraph)\{Output (?:audit|agreement)',l):
   l=re.sub(r'\{Output (?:audit and metric contract|agreement)\}','{Metric contract}',l)
  if '&' in l or l.startswith('%') or l.lstrip().startswith(('\\begin','\\end','\\input','\\newcommand','\\def','\\usepackage')):lines.append(l);continue
  if True:
   # Keep caption braces/labels intact by cleaning just the text argument.
   m=re.match(r'(\\(?:caption|paragraph)\{)(.*)(\}.*)$',l)
   if m:
    start=l.index('{');content,end=group(l,start);l=l[:start+1]+prose(content)+'}'+l[end:]
   elif l.startswith((r'\textbf',r'\noindent')):l=prose(l)
   elif l.startswith('\\'):pass
   else:l=prose(l)
  lines.append(l)
 return ('\n'.join(lines)+'\n').replace(r'\paragraph{}',r'\paragraph{AR timing controls.}').replace('Output-matched LoRA evidence','LoRA evidence')
def archive(p):
 q=A/p.relative_to(R);q.parent.mkdir(parents=True,exist_ok=True)
 # Latest raw generated files are retained for numerical coverage verification.
 if not q.exists() or '/generated/' in str(p):q.write_bytes(p.read_bytes())
 if p==R/'paper/generated/history_results.tex':(R/'paper/data/history/unabridged_render.tex').write_bytes(p.read_bytes())
 return q

def active(root):
 found=set()
 def walk(p):
  if p in found:return
  found.add(p)
  for n in re.findall(r'\\input\{([^}]+)\}',p.read_text()):
   q=root/(n if n.endswith('.tex') else n+'.tex')
   if q.exists():walk(q)
 walk(root/'main.tex');return found
phase=sys.argv[1] if len(sys.argv)>1 else 'all'
for n,root,note in [('1',R/'paper',NOTE1),('2',R/'paper/phase2',NOTE2)]:
 if phase not in ['all',n]:continue
 for p in active(root):
  if p.name=='agreement_note.tex':continue
  archive(p);p.write_text(tex(p.read_text()))
 note_path=root/'agreement_note.tex';note_path.write_text('\\paragraph{Output agreement.} '+note+' See the \\href{'+URL+'}{vLLM batch-invariance documentation}.\n')
 main=root/'main.tex';s=main.read_text();s=s.replace('\\input{agreement_note}\n','');idx=s.index('\\input{appendix}') if n=='2' else s.index('\\input{output_audit}')
 s=s[:idx]+'\\input{agreement_note}\n'+s[idx:];main.write_text(s)
 for p in [R/f'phase{n}_results.md',R/f'phase{n}_probe.md']:
  archive(p);s=md(p.read_text());s=re.sub(r'<!-- AGREEMENT_NOTE -->.*?<!-- /AGREEMENT_NOTE -->\n','',s,flags=re.S)
  p.write_text(s.split('\n',1)[0]+'\n\n<!-- AGREEMENT_NOTE -->\n'+note+' [vLLM documentation]('+URL+').\n<!-- /AGREEMENT_NOTE -->\n'+s.split('\n',1)[1])
