"""Reproduce the three scaling panels from the appendix's recorded observations."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
D=json.loads((P/'audit/table_data.json').read_text())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
colors={'math':'#2878b5','kicad':'#e07b18','nanocoder':'#32944a'};names={'math':'GSM8K','kicad':'KiCad','nanocoder':'NanoCoder'}
fig,ax=plt.subplots(figsize=(4.3,3.1),layout='constrained')
for d in names:
 small=[r for r in D['smalllora']['rows'] if r[0]==d]
 rows=[r for r in D['scalinglora']['rows'] if r[0]==d and r[1]=='maps' and int(r[3])==32]
 points=sorted([(int(r[1].replace(',','')),100+float(r[5].strip('%'))) for r in small]+[(int(r[2]),100*float(r[5])) for r in rows])
 ax.plot(*zip(*points),'-o',ms=3,color=colors[d],label=names[d])
ax.set_xscale('log',base=2);ax.set_xticks([16,128,1024,16384],['16','128','1,024','16,384']);ax.set_xlabel('Response presentations');ax.set_ylabel('Throughput / unadapted (%)');ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.15)
fig.savefig(P/'figures/scaling_examples_corrected.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(4.3,3.1),layout='constrained')
for d in names:
 for obj,style in [('maps','-'),('body','--')]:
  rows=sorted([r for r in D['scalinglora']['rows'] if r[0]==d and r[1]==obj and int(r[2])==4096],key=lambda r:int(r[3]))
  ax.plot([int(r[3]) for r in rows],[100*float(r[5]) for r in rows],style+'o',ms=3,color=colors[d],label=names[d]+(' maps' if obj=='maps' else ' body'))
ax.set_xlabel('Anchors (4,096 presentations)');ax.set_ylabel('Throughput / unadapted (%)');ax.legend(frameon=False,fontsize=6.5,ncol=2);ax.grid(alpha=.15)
fig.savefig(P/'figures/scaling_anchors_corrected.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(4.3,3.1),layout='constrained')
native={'math':219.7874,'gsm':177.9411,'code':151.6250,'chat':89.5033}
for task,col in zip(native,['#2878b5','#e07b18','#32944a','#9467bd']):
 a=sorted([(int(r[1].replace(',','')),100*float(r[4])/native[task]) for r in D['smallcross']['rows'] if r[0]==task])
 b=sorted([(int(r[0]),100*float(r[5])) for r in D['scalingcross']['rows'] if r[2]==task and r[1]==50 and int(r[0])>=8192])
 ax.plot(*zip(*(a+b)),'-',lw=.9,color=col,label={'math':'MATH','gsm':'GSM8K','code':'Code','chat':'Chat'}[task])
 ax.scatter(*zip(*a),s=15,marker='o',color=col);ax.scatter(*zip(*b),s=23,marker='s',facecolors='none',edgecolors=col)
ax.set_xscale('log',base=2);ax.set_xticks([16,128,1024,16384],['16','128','1,024','16,384']);ax.set_xlabel('Training trajectories');ax.set_ylabel('Throughput / native (%)');ax.legend(frameon=False,ncol=2,fontsize=8);ax.grid(alpha=.15)
ax.set_title('Circles: 25% positions; squares: 50%',fontsize=8)
fig.savefig(P/'figures/scaling_transfer_continuous.pdf')
