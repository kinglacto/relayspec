"""Runs one already-released stage, retaining a durable exit receipt."""
import sys,subprocess,json,time
from pathlib import Path
name=sys.argv[1];q=Path('/home/yashas.kotre/spec_decode/phase2_shared_audit/full_queue');q.mkdir(exist_ok=True)
code=subprocess.call(sys.argv[2:]);p=q/(name+('.done' if code==0 else '.failed'));tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps({'exit_code':code,'finished':time.time()}));tmp.replace(p);raise SystemExit(code)
