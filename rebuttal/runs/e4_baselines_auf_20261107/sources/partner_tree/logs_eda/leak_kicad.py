import glob, json, re
from pathlib import Path
import torch
ROOT = Path.home() / "sd2_baseline"
FEAT = Path("/tmp/mukund.hebbar/sd2_features")
sp_tr = json.load(open(ROOT / "data/splits/kicad_train.json"))
sp_ev = json.load(open(ROOT / "data/splits/kicad_eval.json"))
print("split row keys:", list(sp_tr[0]))
def txt(r):
    for k in ("messages",):
        if k in r: return " ".join(m["content"] for m in r[k] if m["role"] == "user")
    return json.dumps(r, sort_keys=True)
norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
tr_txt = {norm(txt(r)) for r in sp_tr}
ev_txt = [norm(txt(r)) for r in sp_ev]
print("normalized text overlap:", sum(t in tr_txt for t in ev_txt))
tr = json.load(open(ROOT / "data/responses/kicad_train.json"))
ev = json.load(open(ROOT / "data/responses/kicad_eval.json"))
tr_p = [r["prompt_token_ids"] for r in tr]; ev_p = [r["prompt_token_ids"] for r in ev]
# template: tokens shared by (almost) every prompt -> remove common prefix/suffix before comparing
def common_prefix(seqs):
    n = min(map(len, seqs)); i = 0
    while i < n and all(s[i] == seqs[0][i] for s in seqs): i += 1
    return i
allp = tr_p + ev_p
pre = common_prefix(allp); suf = common_prefix([s[::-1] for s in allp])
print(f"shared template: prefix {pre} tokens, suffix {suf} tokens; prompt len median {sorted(map(len,allp))[len(allp)//2]}")
core = lambda s: s[pre:len(s) - suf]
def sh(ids, n=8): return {tuple(ids[i:i+n]) for i in range(max(1, len(ids)-n+1))}
trs = [sh(core(p)) for p in tr_p]
res = []
for j, p in enumerate(ev_p):
    s = sh(core(p)); best, bi = max(((len(s & t)/len(s | t), i) for i, t in enumerate(trs)))
    res.append((best, j, bi))
res.sort(reverse=True)
b = [r[0] for r in res]
print(f"template-stripped 8-gram Jaccard: max={b[0]:.3f} >=0.9:{sum(x>=.9 for x in b)} >=0.7:{sum(x>=.7 for x in b)} >=0.5:{sum(x>=.5 for x in b)} median={b[len(b)//2]:.3f}")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(ROOT / "model_staging/dflash_qwen3_4b/target"))
for best, j, bi in res[:3]:
    print(f"--- J={best:.3f} eval#{j} vs train#{bi}")
    print("EVAL :", tok.decode(core(ev_p[j]))[:400].replace("\n", " | "))
    print("TRAIN:", tok.decode(core(tr_p[bi]))[:400].replace("\n", " | "))
ev_set = {tuple(p) for p in ev_p}; tr_set = {tuple(p) for p in tr_p}
for split in ["train", "eval"]:
    paths = sorted(glob.glob(str(FEAT / "kicad" / f"{split}_shard*.pt"))); n = ie = it = 0
    for p in paths:
        for row in torch.load(p, weights_only=True, mmap=True)["rows"]:
            t = tuple(row["prompt_token_ids"]); n += 1; ie += t in ev_set; it += t in tr_set
    print(f"feature cache {split}: {len(paths)} shards, {n} rows; in eval: {ie}; in train: {it}")
