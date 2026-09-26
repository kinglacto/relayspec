#!/usr/bin/env python3
"""Manual release gate for bounded or complete T4 alignment cache."""
import argparse,json
from datetime import datetime,timezone
from t4_alignment_cache import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--domain',required=True,choices=['codealpaca','chat']);p.add_argument('--stage',required=True,choices=['preflight','full']);p.add_argument('--manual-review-note',required=True);p.add_argument('--confirm-zero-unresolved-disagreements',action='store_true');a=p.parse_args()
 assert a.confirm_zero_unresolved_disagreements
 audit=HERE/'validation'/f'T4_{a.domain}_alignment_{a.stage}_audit.json';x=json.loads(audit.read_text());assert x['passed'] and x['pin']==digest(descriptor(a.domain))
 out=HERE/'validation'/f'T4_{a.domain}_alignment_{a.stage}_release.json';out.write_text(json.dumps(dict(passed=True,manual_audit=True,domain=a.domain,stage=a.stage,pin=x['pin'],records=x['records'],unresolved_disagreements=0,manual_review_note=a.manual_review_note,audit=str(audit),released_at=datetime.now(timezone.utc).isoformat()),indent=2)+'\n');print(out)
if __name__=='__main__':main()
