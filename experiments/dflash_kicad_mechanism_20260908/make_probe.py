"""Deterministic preflight selection spans held-out reference-length quartiles."""
from pathlib import Path
import json,sys,dataclasses
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'upstream'))
from erc_validator import run_erc

def main():
 rows=sorted(json.loads((R/'setup/quality.json').read_text()),key=lambda x:(x['reference_full_tokens'],x['group_id']))
 assert len(rows)>=128
 chosen=[rows[int((len(rows)-1)*q)] for q in [.05,.35,.65,.95]]
 (R/'setup/probe.json').write_text(json.dumps(chosen,ensure_ascii=False,indent=2)+'\n')
 audit=[]
 for x in chosen:
  v=run_erc(x['reference']);audit.append({'group_id':x['group_id'],'tokens':x['reference_full_tokens'],'source_url':x['source_url'],'source_seen_in_train':x['source_seen_in_train'],'reference_diagnostic':dataclasses.asdict(v)})
 d={'passed':False,'manual_audit_complete':False,'selection':'5/35/65/95 percentiles of reference sequence length; deterministic before model outputs','rows':audit}
 (R/'validation/kicad_prompt_audit.json').write_text(json.dumps(d,indent=2)+'\n')
 print(json.dumps(d,indent=2))
if __name__=='__main__':main()
