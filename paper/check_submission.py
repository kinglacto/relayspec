"""Check the PDF's submission mechanics and canonical interpretation snapshot."""
from pathlib import Path
import hashlib,json,re,subprocess,unicodedata
P=Path(__file__).resolve().parent;R=P.parent
tex=(P/'main.tex').read_text();aux=(P/'main.aux').read_text()
match=re.search(r'\\newlabel\{maintextend\}\{\{[^}]*\}\{(\d+)\}',aux)
assert match and int(match[1])<=9,'Main text exceeds ICLR initial 9-page limit'
assert '\\iclrfinalcopy' not in tex and '\\@maketitle' not in tex
assert '\\author{}' in tex
for title in ['AI use statement','Reproducibility statement','Ethics statement']:assert title in tex
for file,digest in {'iclr2027_conference.sty':'797deef41724e93761426ac0cbcca46279a91cc650dd1f0ce76a4f08d2098ea6','iclr2027_conference.bst':'2d67552db7ed38ccfccb5957b52f95656e25c249724761d3cf5f7922ad1844c5'}.items():
 assert hashlib.sha256((P/'style'/file).read_bytes()).hexdigest()==digest
prov=json.loads((P/'data/sweep/interpretation_provenance.json').read_text())
assert hashlib.sha256((R/'wmech.md').read_bytes()).hexdigest()==prov['sha256'],'Canonical wmech interpretation changed; review and rebuild paper'
verified=json.loads((P/'data/sweep/verified_vllm_scaling.json').read_text());assert len(verified)==24 and sum(x['exact'] for x in verified)==3072
text=subprocess.check_output(['pdftotext',str(P/'main.pdf'),'-'],text=True)
assert '??' not in text
for private in ['/home/yashas','/tmp/yashas','yashas.kotre','aryama.murthy']:assert private not in text
normalized=' '.join(unicodedata.normalize('NFKC',text).lower().split())
for word in ['repspec','omnidraft','dflare','efficiently aligning','ai use statement']:assert word in normalized,word
assert 'common-input t1' not in normalized and 'phase 2' not in normalized
report={'main_pages':int(match[1]),'official_style_unmodified':True,'anonymous_review_mode':True,'required_AI_disclosure':True,'canonical_interpretation':'wmech.md','verified_vllm_scaling_cells':24,'pdf_sha256':hashlib.sha256((P/'main.pdf').read_bytes()).hexdigest(),'scope':'Formatting and evidence-coverage checks, not certification of experimental correctness or author eligibility','unresolved':['Manual semantic audit reported by the author; external audit artifacts not available in this workspace','No complete matched EDA/RepSpec/DFlare reproduction','Final author review of AI disclosure and submission declarations']}
(P/'submission_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
