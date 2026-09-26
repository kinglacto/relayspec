"""Package self-contained LaTeX sources and rendered assets, without internal raw data."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

here = Path(__file__).resolve().parent
target = here.parents[1] / "papers/phase2_source.zip"
files = [here / name for name in ["main.tex", "appendix.tex", "agreement_note.tex", "extensions_new.tex", "recent_completed.tex", "references.bib"]]
files += sorted((here / "generated").glob("*.tex"))
files += sorted((here / "figures").glob("*.pdf"))
files += [here.parent / "style" / name for name in
          ["iclr2027_conference.sty", "iclr2027_conference.bst", "natbib.sty", "fancyhdr.sty"]]
with ZipFile(target, "w", compression=ZIP_DEFLATED) as z:
    for file in files:
        z.write(file, file.relative_to(here.parent))
    z.writestr("README.txt", """Teach the Interface, Keep the Drafter: Cross-Model Speculative Decoding

Compile from the phase2 directory:
  tectonic -X compile main.tex
or use a standard XeLaTeX/BibTeX workflow.

This archive contains the manuscript, bibliography, generated tables/plots and
ICLR style. It does not contain model weights, internal provenance paths or raw
generated text. All 52 optimized non-AR vLLM cells are included.

The full evidence snapshots and regeneration/check scripts are in the working
repository's paper/phase2 directory. This archive recompiles the manuscript;
it does not regenerate experiments or certify their scientific conclusions.
""")
print(target)
