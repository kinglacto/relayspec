"""Fetch small operational/training metadata only; caches and model exports stay remote."""
from launch import *
def main():
 job=c.access()
 try:
  data=json.loads(c.c.remote("from pathlib import Path\nimport json\npaths=list(Path('modules').glob('*/*/*.json'))+list(Path('validation').glob('*.json'))\nprint(json.dumps({str(p):json.loads(p.read_text()) for p in paths}))"))
 finally:c.c.ssh('scancel '+job)
 for path,x in data.items():
  p=R/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
 print('Fetched',len(data),'metadata files')
if __name__=='__main__':main()
