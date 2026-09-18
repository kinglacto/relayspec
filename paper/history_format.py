"""Pure Markdown table parsing and LaTeX conversion."""
import re
def tables(s):
 out=[];ls=s.splitlines();i=0;section='Results'
 while i<len(ls):
  if ls[i].startswith('## '):section=ls[i][3:].strip()
  if ls[i].startswith('### '):section=ls[i][4:].strip()
  if ls[i].startswith('|') and i+1<len(ls) and re.fullmatch(r'[| :\-]+',ls[i+1]):
   head=[c.strip() for c in ls[i].strip().strip('|').split('|')];i+=2;rows=[]
   while i<len(ls) and ls[i].startswith('|'):
    rows.append([c.strip() for c in ls[i].strip().strip('|').split('|')]);i+=1
   assert all(len(x)==len(head) for x in rows)
   out.append({'section':section,'header':head,'rows':rows})
  else:i+=1
 return out
chars={'&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}','\\':r'\textbackslash{}',
'×':r'\(\times\)','→':r'\(\to\)','−':'-','–':'--','—':'---','≥':r'\(\ge\)','≤':r'\(\le\)','±':r'\(\pm\)','τ':r'\(\tau\)','μ':r'\(\mu\)','µ':r'\(\mu\)','∥':r'\(\parallel\)','⊥':r'\(\perp\)','∈':r'\(\in\)','…':r'\ldots{}','’':"'",'“':'``','”':"''"}
def esc(s):return ''.join(chars.get(c,c) for c in s).replace(r'\_',r'\_\allowbreak{}').replace('/',r'/\allowbreak{}').replace(',',r',\allowbreak{}').replace('Accepted',r'Ac\-cepted').replace('Acceptance',r'Ac\-ceptance')
def tex(s):
 chunks=re.split(r'(\$[^$]+\$|`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\([^)]*\))',s);out=[]
 for x in chunks:
  if x.startswith('$'):out.append(x)
  elif x.startswith('`'):
   value=x[1:-1]
   out.append(r'\nolinkurl{'+value+'}' if re.fullmatch(r'[0-9a-f]{32,64}',value) else r'\texttt{'+esc(value)+'}')
  elif x.startswith('**'):out.append(r'\textbf{'+tex(x[2:-2])+'}')
  elif x.startswith('[') and '](' in x:out.append(tex(x[1:x.index('](')]))
  else:out.append(esc(x))
 return ''.join(out)
