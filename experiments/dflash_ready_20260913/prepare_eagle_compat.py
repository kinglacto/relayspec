"""Explicit Qwen3 head_dim compatibility patch, generation algorithm unchanged."""
from pathlib import Path
import shutil,difflib,json,hashlib
R=Path(__file__).resolve().parent;src=R/'upstream/EAGLE';dst=R/'compat/EAGLE'
shutil.copytree(src,dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
p=dst/'eagle/model/cnets.py';old=p.read_text();new=old.replace('self.head_dim = self.hidden_size // self.num_heads',"self.head_dim = getattr(config, 'head_dim', self.hidden_size // self.num_heads)").replace('if (self.head_dim * self.num_heads) != self.hidden_size:',"if not hasattr(config, 'head_dim') and (self.head_dim * self.num_heads) != self.hidden_size:").replace('attn_output.reshape(bsz, q_len, self.hidden_size)','attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)')
assert old!=new;p.write_text(new)
(R/'setup/eagle_qwen3_head_dim.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='upstream/eagle/model/cnets.py',tofile='compat/eagle/model/cnets.py')))
(R/'setup/eagle_compat.json').write_text(json.dumps({'upstream':json.loads((R/'setup/eagle_source.json').read_text()),'deviation':'honor explicit Qwen3 head_dim=128, allow attention width4096 vs model width2560, reshape accordingly; pretraining_tp1 only','patched_sha256':hashlib.sha256(new.encode()).hexdigest(),'tree_generation':'unchanged','gpu_validation':'pending; not launched'},indent=2))
