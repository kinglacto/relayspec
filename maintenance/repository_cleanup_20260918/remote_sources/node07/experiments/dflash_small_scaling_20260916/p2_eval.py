from pathlib import Path
import sys
E=Path(__file__).resolve().parent;p=E.parent/'dflash_phase2_20260913/evaluate.py';sys.path.insert(0,str(p.parent))
s=p.read_text().replace("export=(R/", "export=(R/")
s=s.replace("(R/'runs'/a.cell/'export')", "(NEW/'p2/runs'/a.cell/'export')")
s=s.replace("if a.preflight and a.cell:export=R/'validation_fits'/a.cell/'export'", "if a.preflight and a.cell:export=NEW/'p2/runs'/a.cell/'export'")
s=s.replace("dest=R/('validation_eval'", "dest=NEW/'p2'/('validation_eval'")
exec(compile(s,str(p),'exec'),{'__name__':'__main__','__file__':str(p),'NEW':E})
