"""Disjoint prompt shards, balanced reversed condition orders, same live target."""
import argparse,subprocess,sys
p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);a=p.parse_args()
orders=[['native','mapper','body'],['body','mapper','native'],['mapper','native','body'],['body','native','mapper']]
for variant in orders[a.worker]:
 subprocess.run([sys.executable,'evaluate.py','--variant',variant,'--worker',str(a.worker),'--workers','4'],check=True)
