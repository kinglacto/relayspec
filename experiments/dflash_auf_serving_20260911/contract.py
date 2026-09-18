"""Render only after selecting the target; preserve each adapter's prompt contract."""
def messages(domain,text,systems):
 if domain==0:
  return [{'role':'user','content':"Solve the math problem. Show brief reasoning, then end with '#### <answer>'.\n\nProblem: "+text+'\nSolution:'}]
 name=['math','kicad','nanocoder'][domain]
 return [{'role':'system','content':s} for s in systems[name]]+[{'role':'user','content':text}]
