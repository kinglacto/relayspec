import difflib, json, re
from pathlib import Path
ROOT = Path.home() / "sd2_baseline"
tr = json.load(open(ROOT / "data/splits/kicad_train.json")); ev = json.load(open(ROOT / "data/splits/kicad_eval.json"))
P = lambda r: r["prompt"] if isinstance(r["prompt"], str) else json.dumps(r["prompt"])
# remove lines common to >=90% of prompts (the fixed instruction template)
from collections import Counter
cnt = Counter(l for r in tr for l in set(P(r).splitlines()))
tmpl = {l for l, c in cnt.items() if c >= 0.9 * len(tr)}
spec = lambda r: "\n".join(l for l in P(r).splitlines() if l not in tmpl).strip()
print(f"template lines removed: {len(tmpl)}")
trs = [spec(r) for r in tr]; evs = [spec(r) for r in ev]
print("exact task-spec overlap:", len(set(trs) & set(evs)))
def w(s): return set(re.findall(r"\w+", s.lower()))
trw = [w(s) for s in trs]
res = sorted(((max((len(w(e) & t) / max(1, len(w(e) | t)), i) for i, t in enumerate(trw)), j) for j, e in enumerate(evs)), reverse=True)
b = [r[0][0] for r in res]
print(f"task-spec word Jaccard to nearest train: max={b[0]:.3f} >=0.9:{sum(x>=.9 for x in b)} >=0.8:{sum(x>=.8 for x in b)} >=0.6:{sum(x>=.6 for x in b)} median={b[len(b)//2]:.3f}")
for (best, i), j in res[:3]:
    print(f"--- J={best:.3f}\nEVAL : {evs[j][:500]!r}\nTRAIN: {trs[i][:500]!r}")
# are reference netlists (targets) duplicated? compare eval references to train references
R = lambda r: r["reference"]
print("exact reference-netlist overlap:", len({R(r) for r in tr} & {R(r) for r in ev}))
