"""Package editable PDF-build sources, without internal report snapshots."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parent
files = ['historical_results.tex', 'auf_probe_methods.tex', 'generated/auf_probe_main.tex', 'pooled_methods.tex', 'main.tex', 'methods.tex', 'new_results.tex', 'new_methods.tex', 'latest_results.tex', 'latest_methods.tex', 'generated/deployment_metrics.tex', 'references.bib', 'main.bbl',
         'generated/evidence_counts.tex',
         'generated/all_results.tex', 'style/iclr2027_conference.sty',
         'style/iclr2027_conference.bst', 'style/provenance.json']
files += [str(p.relative_to(root)) for p in sorted((root / 'figures').glob('*.pdf'))]
readme = '''# One Drafter, Many LoRAs — editable manuscript

Compile main.tex with Tectonic, or PDFLaTeX + BibTeX + two PDFLaTeX passes.
The existing ICLR 2027 style and all generated figures/tables are included.
This is an expanded reading draft; framing and page allocation remain provisional.
No Python or GPU is needed to compile this archive.

This archive contains the manuscript's PDF-build inputs. Internal report
snapshots, GPU artifacts, figure-generation code and data audits remain in
the full paper/ working directory; they are not included here. The original
research artifacts are not represented as publicly released.

The title and PDF metadata omit manuscript authors. Public model/dataset
publisher identifiers and bibliographic author names identify cited sources.
The header says Preprint; this is not a submission or acceptance claim.
'''
with ZipFile(root / 'steering_the_draft_source.zip', 'w', ZIP_DEFLATED) as archive:
    for name in files:
        archive.write(root / name, name)
    archive.writestr('README.md', readme)
print('Packaged editable manuscript: steering_the_draft_source.zip')
