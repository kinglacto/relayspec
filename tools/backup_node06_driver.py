"""CPU-only backup orchestration, executed on master inside spec_decode."""
import sys,subprocess,json,time,shlex
from pathlib import Path
meta=Path(sys.argv[1]);cfg=json.loads((meta/'config.json').read_text());status=meta/'status.json'
def put(x):
 p=status.with_suffix('.tmp');p.write_text(json.dumps(x,indent=2));p.replace(status)
def ssh(node,cmd):return subprocess.run(['ssh','-o','ServerAliveInterval=15',node,cmd],check=True,capture_output=True,text=True).stdout
put({'state':'starting','destination':cfg['destination'],'expected_file_bytes':cfg['bytes']})
try:
 ssh('node12','mkdir -p '+shlex.quote(cfg['destination']))
 free=int(ssh('node12','df -B1 --output=avail '+shlex.quote(cfg['destination'])).splitlines()[-1]);assert free>cfg['bytes']+50*1024**3
 worker=str(meta/'backup_stream.py')
 def cmd(mode,root,name):return shlex.join(['env','BACKUP_MAX_BYTES='+str(cfg.get('max_stream_bytes',1000000000000)),'ionice','-c','3','nice','-n','10','python3',worker,mode,root,str(meta/'paths.nul'),str(meta/name)])
 source=subprocess.Popen(['ssh','-o','ServerAliveInterval=15','node06',cmd('send',cfg['source'],'source.json')],stdout=subprocess.PIPE)
 dest=subprocess.Popen(['ssh','-o','ServerAliveInterval=15','node12',cmd('receive',cfg['destination'],'destination.json')],stdin=source.stdout)
 source.stdout.close();dr=dest.wait();sr=source.wait();assert (sr,dr)==(0,0),(sr,dr)
 a=json.loads((meta/'source.json').read_text());b=json.loads((meta/'destination.json').read_text());assert a['state']==b['state']=='complete' and a['sha256']==b['sha256'] and a['bytes']==b['bytes']
 verify="from pathlib import Path;import json,os; r=Path("+repr(cfg['destination'])+");xs=json.loads(Path("+repr(str(meta/'inventory.json'))+").read_text())['files'];bad=[x['path'] for x in xs if (not (r/x['path']).is_symlink() or os.readlink(r/x['path'])!=x['target']) if x['type']=='symlink']" if False else ""
 verify="""from pathlib import Path
import json,os
r=Path(DEST);xs=json.loads(Path(MANIFEST).read_text())['files'];bad=[]
for x in xs:
 p=r/x['path']
 if x['type']=='symlink':ok=p.is_symlink() and os.readlink(p)==x['target']
 else:ok=p.is_file() and not p.is_symlink() and p.stat().st_size==x['bytes']
 if not ok:bad.append(x['path'])
assert not bad,bad[:20]
print(len(xs))""".replace('DEST',repr(cfg['destination'])).replace('MANIFEST',repr(str(meta/'inventory.json')))
 count=int(ssh('node12',shlex.join(['python3','-c',verify])).strip())
 ssh('node12',shlex.join(['cp',str(meta/'inventory.json'),cfg['destination']+'/BACKUP_MANIFEST.json']))
 put({'state':'complete','destination':cfg['destination'],'verified_entries':count,'archive_sha256':a['sha256'],'bytes':a['bytes'],'seconds':b['seconds'],'MB_s':b['MB_s'],'source_deleted':False})
except BaseException as e:
 put({'state':'failed','error':repr(e),'destination':cfg['destination'],'partial_backup_preserved':True});raise
finally:
 for j in cfg['leases'].values():subprocess.run(['scancel',j],check=False)
