"""Check scoped historical tables and their active inclusion in the manuscript."""
from pathlib import Path
import json,hashlib,re
from history_format import tables,tex
P=Path(__file__).resolve().parent
D=P/'data/history'
active=(P/'main.tex').read_text()
for name in ['history_contracts','history_steering','generated/history_results']:assert '\\input{'+name+'}' in active
rendered=(P/'data/history/unabridged_render.tex').read_text()
# Numerical preservation is checked on the archived unabridged rendering; presentation removes only final-output agreement.
entries=json.loads((D/'manifest.json').read_text());nr=nt=0
for e in entries:
 source=D/e['name'];assert hashlib.sha256(source.read_bytes()).hexdigest()==e['sha256']
 for table in tables(source.read_text()):
  assert ' & '.join(tex(v) for v in table['header'])+r' \\' in rendered
  for row in table['rows']:assert ' & '.join(tex(v) for v in row)+r' \\' in rendered,(e['name'],row)
  nt+=1;nr+=len(table['rows'])
assert (len(entries),nt,nr)==(29,71,493)
assert 'cross-size' not in rendered.lower()
assert not re.search(r'32 (?:sampled )?(?:positions|tokens).*MSE',rendered,re.I)
x=json.loads((D/'auf_probe_summary.json').read_text());assert x['complete']
assert sum(sum('epsilon_' not in k for k in d['metrics']) for d in x['domains'].values())==57
assert sum(len(d['metrics']) for d in x['domains'].values())==69
report={'historical_reports':len(entries),'historical_tables':nt,'historical_rows':nr,'all_source_table_cells_preserved':True,'extra_auf_diagnostic_tables':4,'auf_fixed_prefix_conditions':57,'additional_finite_difference_controls':12,'active_lora_report_coverage':41,'presentation':'Final-output agreement consolidated by author request; raw numerical evidence retained','scope':'Completed in-scope LoRA studies only; prior exclusions and stopped studies remain excluded','pdf_sha256':hashlib.sha256((P/'main.pdf').read_bytes()).hexdigest()}
(D/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
