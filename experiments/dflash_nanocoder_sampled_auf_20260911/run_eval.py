import subprocess,sys,argparse
p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);a=p.parse_args()
for v in (['native','mapped'] if a.worker%2==0 else ['mapped','native']):subprocess.run([sys.executable,'evaluate.py','--worker',str(a.worker),'--variant',v],check=True)
