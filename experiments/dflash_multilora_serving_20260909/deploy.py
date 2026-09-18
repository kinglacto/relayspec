"""Start one finite, loopback-only serving job under the shared GPU budget."""
import argparse,json
from pathlib import Path
import control as c
from launch import EXTRA
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['native','mapped'],default='mapped');p.add_argument('--port',type=int,default=18500);p.add_argument('--minutes',type=int,default=30);a=p.parse_args()
assert 1024<=a.port<=65535 and 2<=a.minutes<=120
assert json.loads((Path(__file__).resolve().parent/'validation/scale_gate.json').read_text())['passed']
stage=f'deploy_{a.mode}_{a.port}'
c.shell(stage,'exec python server.py',EXTRA+f'\nexport SD_BATCH_MODE={a.mode}\nexport SD_PORT={a.port}')
c.sync();c.c.submit(stage,minutes=a.minutes)
