"""Check manuscript evidence coverage and build integrity; launches no experiments."""
from pathlib import Path
import hashlib
import json
import re
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
main = (HERE / "main.tex").read_text()
appendix = (HERE / "appendix.tex").read_text()
text = main + appendix
for source in re.findall(r"\\input\{([^}]+)\}", text):
    assert (HERE / (source + ".tex")).exists(), source
for figure in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text):
    assert (HERE / figure).exists(), figure

keys = set(re.findall(r"@\w+\{([^,]+),", (HERE / "references.bib").read_text()))
for citation in re.findall(r"\\cite\w*\{([^}]+)\}", text):
    assert set(citation.split(",")) <= keys, citation
primary=(HERE / "generated/transfer_main.tex").read_text()
assert 'N/A' not in primary
for pair in ['T1','T3']:
    for task in ['math','gsm','code','chat']:
        row=next(line for line in primary.splitlines() if line.startswith(pair+' & '+task+' &'))
        cells=row.split('&')
        assert cells[2].strip()!='---' and cells[5].strip()!='---'
assert 'generated/ar_inventory' in appendix
for i in range(1, 16):
    assert f"generated/probe_{i:02}" in appendix, i
for source in ["scaling_all", "transfer_pooled", "result_05", "result_08", "result_09",
               "result_26", "result_27", "result_00_performance", "result_00_comparisons", "result_00_cost"]:
    assert "generated/" + source in appendix, source

scaling = json.loads((HERE / "data/scaling.json").read_text())
assert len(scaling) == 32
assert len({(x["n"], x["coverage"], x["task"]) for x in scaling}) == 32
assert not any(x["n"] == 16384 and x["coverage"] == 100 for x in scaling)
for row in scaling:
    stem = f"T1_mse{row['coverage']}_n{row['n']}_e3_lr0.001_{row['task']}_part"
    shards = [json.loads(p.read_text()) for p in (HERE / "data").glob(stem + "*.json")]
    assert all(x["complete"] for x in shards)
    rows = [r for x in shards for r in x["rows"]]
    assert len(rows) == len({r["id"] for r in rows}) == 128
    assert abs(sum(r["mean_tps"] for r in rows) / 128 - row["tps"]) < 1e-8

sv=json.loads((HERE/'data/optimized_serving.json').read_text())
for name, count, protocol_columns in [("serving_main", 8, 2), ("serving_t1", 16, 3),
                                       ("serving_other", 12, 3), ("serving_latency", 52+len(sv.get("ar_cells",[])), 4)]:
    rows = [line.split(r"\\")[0].split("&") for line in
            (HERE / "generated" / (name + ".tex")).read_text().splitlines()
            if re.match(r"T[1-4] &", line)]
    assert len(rows) == count, (name, len(rows))
    for row in rows:
        pending = {3,5,7,9} if name=='serving_main' and len(row)==10 else {3,7} if name in ['serving_t1','serving_other'] else set()
        assert all(cell.strip() for i,cell in enumerate(row) if i>=protocol_columns and i not in pending), name
        if pending:
            cs=[c for c in sv['comparisons'] if c['pair']==row[0].strip() and c['clients']==int(row[1 if name=='serving_main' else 2].strip())]
            if name=='serving_main':
                for i,task in zip([3,5,7,9],['math','gsm','code','chat']):
                    v=next(c['map_ar'] for c in cs if c['task']==task)
                    assert row[i].strip()==(f'{v:.3f}' if v is not None else '')
            else:
                c=next(c for c in cs if c['task']==row[1].strip())
                for i,key in [(3,'ar_tps'),(7,'map_ar')]:
                    v=c[key];assert row[i].strip()==(f'{v:.3f}' if v is not None else '') 

sv=json.loads((HERE/'data/optimized_serving.json').read_text())
assert all('generated/'+x in appendix for x in ['serving_accounting','serving_survival','legacy_serving_31','legacy_serving_35','legacy_serving_37','legacy_serving_38','lora_coverage'])
assert len(sv['cells'])==52 and len(sv['comparisons'])==28
for c in sv['cells']:
    assert abs(c['tps']-c['tokens']/c['seconds'])<1e-9
    assert abs(c['acceptance']-(1+c['accepted']/c['steps']))<1e-9
for name,digest in sv['source_sha256'].items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
for name, digest in json.loads((HERE / "evidence_manifest.json").read_text()).items():
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name

log = (HERE / "main.log").read_text()
for issue in ["Overfull", "Missing character:", "undefined references", "undefined citations"]:
    assert issue not in log, issue
assert not re.search(r"Citation .* undefined", log)
assert not re.search(r"Reference .* undefined", log)
pdf_text = subprocess.check_output(["pdftotext", "-layout", str(HERE / "main.pdf"), "-"], text=True)
assert "??" not in pdf_text
pages = pdf_text.split("\f")
appendix_page = next(i + 1 for i, p in enumerate(pages) if "REPRODUCIBLE TRAINING" in p.upper()
                     or "R EPRODUCIBLE TRAINING" in p.upper())
assert appendix_page <= 11, appendix_page
report = {
    "passed": True, "scaling_rows": len(scaling), "selected_transfer_rows": 16,
    "included_probe_tables": 15, "complete_per_arm_serving_cells": 52,
    "appendix_first_page": appendix_page,
    "pdf_sha256": hashlib.sha256((HERE / "main.pdf").read_bytes()).hexdigest(),
    "scope": "Numerical source coverage, complete serving tables, references, and TeX layout; not a scientific acceptance guarantee."
}
(HERE / "build_checks.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
