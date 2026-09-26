"""CPU-only preparation: stop at the release gate, before engine load or output creation."""
import argparse, sys
from common import *
import collect_missing
p=argparse.ArgumentParser();p.add_argument('--scope',required=True);a=p.parse_args()
def inspect(path,contract):
    import inspect as introspection
    local=introspection.currentframe().f_back.f_locals
    write(HERE/'validation'/f'pending_collection_{a.scope}.json',dict(contract=contract,payload=local['contract'],release_path=str(path)))
    print('Prepared collection contract',a.scope,contract,flush=True)
    raise SystemExit(0)
collect_missing.require_release=inspect
sys.argv=['collect_missing.py','--scope',a.scope,'--stage','generate']
collect_missing.main()
