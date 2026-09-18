"""Run the unchanged causal capture, caching its immutable provenance digest."""
import sys,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HERE))
spec=importlib.util.spec_from_file_location('causal_capture',HERE/'data.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
pair=sys.argv[1];fp=m.fingerprint(pair)
m.fingerprint=lambda requested: fp if requested==pair else (_ for _ in ()).throw(ValueError(requested))
m.capture(pair,False)
