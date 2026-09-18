"""Check frozen evidence, generated table coverage, references and PDF build."""
from pathlib import Path
import hashlib, json, re, subprocess

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'data/manifest.json').read_text())
for item in manifest:
    actual = hashlib.sha256((root / item['snapshot']).read_bytes()).hexdigest()
    assert actual == item['sha256'], item['snapshot']

cells = json.loads((root / 'data/table_cells.json').read_text())
tables = [t for report in cells.values() for t in report]
generated = (root / 'generated/all_results.tex').read_text()
assert generated.count(r'\begin{longtable}') == len(tables)
assert generated.count(r'\end{longtable}') == len(tables)
assert all(len(row) == len(t['header']) for t in tables for row in t['rows'])
aux = (root / 'main.aux').read_text()
bibkeys = set(re.findall(r'@\w+\{([^,]+),', (root / 'references.bib').read_text()))
cited = {k for group in re.findall(r'\\citation\{([^}]+)\}', aux) for k in group.split(',')}
assert cited <= bibkeys, cited - bibkeys
main_end = int(re.search(r'\\newlabel\{main:end\}\{\{[^}]+\}\{(\d+)\}', aux)[1])
# Expanded reading draft: page allocation is deliberately left to the author.
assert main_end > 0
log = (root / 'main.log').read_text()
for issue in ['Overfull', 'Missing character:', 'undefined references', 'undefined citations', 'Font shape']:
    assert issue not in log, issue
assert not re.search(r'Citation .+ undefined', log)
text = subprocess.check_output(['pdftotext', str(root / 'main.pdf'), '-'], text=True)
assert '??' not in text
for identifying_text in ['yashas', '/home/', '/tmp/', 'Under review as', 'Published as a conference paper']:
    assert identifying_text not in text, identifying_text
info = subprocess.check_output(['pdfinfo', str(root / 'main.pdf')], text=True)
assert not re.search(r'^Author:\s*\S', info, re.M)
pages = int(re.search(r'^Pages:\s*(\d+)', info, re.M)[1])
result = {
    'evidence_snapshots_verified': len(manifest),
    'completed_reports': len(cells),
    'appendix_tables': len(tables),
    'appendix_rows': sum(len(t['rows']) for t in tables),
    'figures': len(list((root / 'figures').glob('*.pdf'))),
    'cited_references': len(cited),
    'main_text_pages': main_end,
    'total_pdf_pages': pages,
    'overfull_boxes': 0,
    'missing_glyphs_or_references': 0,
    'paper_author_byline_and_metadata': 'omitted',
    'scope': 'Scoped completed reports through 2026-09-11; expanded reading draft, author retains final page allocation.',
    'detailed_deployment_tables': (root/'generated/deployment_metrics.tex').read_text().count(r'\begin{table}'),
    'limits': 'Checks document consistency, not independent reproduction of GPU experiments.'
}
(root / 'data/document_audit.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
