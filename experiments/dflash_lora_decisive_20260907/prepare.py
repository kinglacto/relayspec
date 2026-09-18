from common import *
for d in ['features','rollouts','exports','modules','measurements','results','validation']: (R/d).mkdir(exist_ok=True)
for tag,src in [('adapted',SOURCE/'features/full'),('check_native',SOURCE/'features/check_native'),('check_boundary',SOURCE/'features/check_boundary')]:
 p=R/'features'/tag
 assert src.exists(),str(src)
 if not p.exists():p.symlink_to(src,target_is_directory=True)
put(R/'validation/prepared.json',{'passed':True,'cache_reused':str(SOURCE),'check_shards':len(list((R/'features/check_native').glob('*.pt')))})
