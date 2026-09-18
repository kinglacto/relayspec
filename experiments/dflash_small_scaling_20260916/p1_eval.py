from pathlib import Path
import os
E=Path(__file__).resolve().parent
p=E.parent/'dflash_transformers_20260912/benchmark.py';s=p.read_text()
s=s.replace("out=R/'measurements'/", "out=NEW/'p1/measurements'/")
s=s.replace("weights=load_file(str(R/'assets'/f'{d}_{name}.safetensors'))", "weights=load_file(str(NEW/'p1/exports'/f'{d}_n{os.environ[\"SD_EXAMPLES\"]}_a32'/'maps_full/model.safetensors'))\n  weights={'fc.weight':weights['fc.weight']}")
exec(compile(s,str(p),'exec'),{'__name__':'__main__','__file__':str(p),'NEW':E})
