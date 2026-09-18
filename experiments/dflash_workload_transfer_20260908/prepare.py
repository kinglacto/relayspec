from common import *
for d in ['features','rollouts','exports','modules','measurements']:(R/d).mkdir(exist_ok=True)
for tag,path in [('check_native',R/'features/check_subtitle'),('check_boundary',SOURCE/'features/check_boundary')]:
 p=R/'features'/tag
 if not p.is_symlink():p.symlink_to(path,target_is_directory=True)
