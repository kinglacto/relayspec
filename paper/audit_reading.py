"""Check retained cells, explicit evidence scope and new manuscript claims."""
from pathlib import Path
import hashlib,json,re,subprocess,tarfile
P=Path(__file__).resolve().parent;R=P.parent
cells=json.loads((P/'data/table_cells.json').read_text())
manifest=json.loads((P/'data/manifest.json').read_text())
with tarfile.open(P/'versions/before_20260911_update.tar.gz') as archive:
 previous=json.load(archive.extractfile('paper/data/table_cells.json'))
preserved=[]
for entry in manifest:
 source=R/entry['path']
 assert hashlib.sha256(source.read_bytes()).hexdigest()==entry['source_sha256'],entry['path']
 name=Path(entry['snapshot']).name
 if name in previous and not entry.get('selection'):
  assert cells[name]==previous[name],name
  preserved.append(name)
# Each scoped table cell must occur verbatim in the original report; no invented replacement numbers.
for entry in manifest:
 if entry.get('selection') and '/reports/' in entry['snapshot']:
  source=(R/entry['path']).read_text()
  for table in cells[Path(entry['snapshot']).name]:
   for row in table['rows']:
    for cell in row:assert cell in source,cell
text='\n'.join((P/n).read_text() for n in ['main.tex','methods.tex','new_results.tex','new_methods.tex','latest_results.tex','latest_methods.tex','pooled_methods.tex','historical_results.tex','auf_probe_methods.tex','generated/auf_probe_main.tex'])
checks=[]
def require(value,source):
 assert value in text,(value,source)
 checks.append({'value':value,'source':source})
for mode in ['oracle','learned']:
 d=json.loads((P/f'data/auf_serving_{mode}.json').read_text())
 assert d['complete'] and d['exact_requests']==1536
 assert d['selection']['unique_examples_per_domain']==4096
 for c in d['comparisons']:require(f"{c['speedup_vs_native']:.4f}",mode)
 for r in d['metrics']:
  require(f"{r['tokens_per_second']:.2f}",mode)
  assert abs(1+r['accepted']/r['iterations']-r['tau'])<1e-12
  assert abs(sum(r['survival'])-r['accepted']/r['iterations'])<1e-10
  assert abs(r['tokens']/r['seconds']-r['tokens_per_second'])<1e-10
 for rep in [0,1]:
  rows=[r for r in d['metrics'] if r['repeat']==rep]
  assert rows[0]['tokens']==rows[1]['tokens']
 assert d['router']['confusion_matrix']==[[128,0,0],[0,128,0],[1,0,127]]
 require(f"{d['router']['training_seconds_cpu']:.3f}",'router fit')
for value in ['1.2593','1.3389','1.0590','3.83','10.51','4.54','1.3358','0.6690']:
 require(value,'standalone source report cells')
 allcells=' '.join(c for ts in cells.values() for t in ts for r in t['rows'] for c in r)
 assert value in allcells,value
# Check the delivered text and every included textual build input for excluded adapter identifiers.
excluded=re.compile(r'\brust\b|\bCS\b|Computer[- ]Science[- ]AWQ|Strandset|rust-mentor|Irfanuruchi',re.I)
pdftext=subprocess.check_output(['pdftotext',str(P/'main.pdf'),'-'],text=True)
assert not excluded.search(pdftext),excluded.search(pdftext)
for n in ['main.tex','methods.tex','new_results.tex','new_methods.tex','latest_results.tex','latest_methods.tex','generated/all_results.tex','generated/deployment_metrics.tex','pooled_methods.tex','historical_results.tex','auf_probe_methods.tex','generated/auf_probe_main.tex']:
 assert not excluded.search((P/n).read_text()),n
for name,ts in cells.items():
 assert not excluded.search(json.dumps(ts)),name
out={'passed':True,'unchanged_retained_report_tables':len(preserved),'scoped_table_cells_checked_against_source':True,'completed_reports':len(cells),'numerical_claim_checks':checks,'editorial_status':'Expanded reading draft; final framing and main/appendix allocation remain with the author.','limits':'Document/provenance checks, not independent reproduction of GPU measurements.'}
(P/'data/reading_audit.json').write_text(json.dumps(out,indent=2)+'\n')
print('Reading audit passed:',len(preserved),'unchanged retained reports;',len(checks),'new numerical claim checks.')

# Validate the newly added pooled/AR tables against saved complete results.
for policy in ['oracle','learned']:
 d=json.loads((P/f'data/pooled_{policy}.json').read_text())
 assert d['complete'] and d['exact_new_requests']==1536
 for r in d['metrics']:
  assert abs(r['tokens']/r['seconds']-r['tokens_per_second'])<1e-10
  assert f"{r['tokens_per_second']:.2f}" in (P/'pooled_methods.tex').read_text()
 for c in d['comparisons']:
  assert f"{c['pooled_vs_fresh_AR']:.4f}" in (P/'pooled_methods.tex').read_text()
for r in json.loads((P/'data/pooled_ar_audit.json').read_text()):
 assert r['exact'] and r['jit']==0 and r['jit_before']==r['jit_after']
 assert r['before_worker'][0]['drafter_count']==0
print('Pooled/AR evidence audit passed.')

# New final-AUF intervention claims are sourced from completed, frozen probes.
d=json.loads((P/'data/auf_probe_summary.json').read_text());assert d['complete']
for domain in d['domains'].values():
 for k in ['native','individual_full','individual_mean','individual_centered','pooled_full','pooled_svd2']:
  assert f"{domain['metrics'][k]['fixed_prefix_draft_length']:.3f}" in (P/'generated/auf_probe_main.tex').read_text()
assert 'have not been repeated on the final sampled-AUF bank' not in text
assert '93.11' not in pdftext and '640,547' not in pdftext
labels=re.findall(r'\\label\{([^}]+)\}',text)
assert len(labels)==len(set(labels)),[x for x in labels if labels.count(x)>1]
print('Final-AUF narrative audit passed.')
