from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent
for p,h in json.loads((R/'setup/frozen_manifest.json').read_text()).items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
(R/'results').mkdir(exist_ok=True);(R/'results/router.json').write_text((R/'setup/router_fit.json').read_text())
print('FROZEN_ROUTER_VERIFIED')
