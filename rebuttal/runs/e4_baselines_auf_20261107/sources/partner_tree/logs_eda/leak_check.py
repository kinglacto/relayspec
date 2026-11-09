"""Train/eval leakage audit for the LoRA-target splits used by the SD2, RelaySpec and EDA arms."""
import glob, hashlib, json, re, sys
from pathlib import Path
import torch

ROOT = Path.home() / "sd2_baseline"
FEAT = Path("/tmp/mukund.hebbar/sd2_features")


def user_text(msgs):
    return " ".join(m["content"] for m in msgs if m["role"] == "user")


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def shingles(ids, n=8):
    return {tuple(ids[i:i + n]) for i in range(max(1, len(ids) - n + 1))}


for d in ["gsm8k", "nanocoder", "kicad"]:
    print(f"===== {d}")
    tr = json.load(open(ROOT / f"data/responses/{d}_train.json"))
    ev = json.load(open(ROOT / f"data/responses/{d}_eval.json"))
    tr_p = [tuple(r["prompt_token_ids"]) for r in tr]
    ev_p = [tuple(r["prompt_token_ids"]) for r in ev]
    print(f"responses: train={len(tr)} (unique prompts {len(set(tr_p))}), eval={len(ev)} (unique {len(set(ev_p))})")
    print(f"  exact prompt-token overlap train∩eval: {len(set(tr_p) & set(ev_p))}")
    # eval prompt contained inside a training sequence (prompt+response)?
    tr_full = [r["full_ids"] for r in tr]
    # near-duplicate prompts: 8-gram Jaccard of prompt tokens
    tr_sh = [shingles(list(p)) for p in tr_p]
    worst = []
    for p in ev_p:
        s = shingles(list(p))
        best = max(len(s & t) / len(s | t) for t in tr_sh)
        worst.append(best)
    worst.sort(reverse=True)
    print(f"  near-dup prompt 8-gram Jaccard vs nearest train prompt: max={worst[0]:.3f}, "
          f">=0.9: {sum(w >= 0.9 for w in worst)}, >=0.7: {sum(w >= 0.7 for w in worst)}, median={worst[len(worst)//2]:.3f}")
    # text-level check from the split files
    sp_tr = json.load(open(ROOT / f"data/splits/{d}_train.json"))
    sp_ev = json.load(open(ROOT / f"data/splits/{d}_eval.json"))
    get = lambda x: x["train"] if isinstance(x, dict) and "train" in x else x
    tr_rows = sp_tr["train"] if isinstance(sp_tr, dict) and "train" in sp_tr else sp_tr
    ev_rows = sp_ev["eval"] if isinstance(sp_ev, dict) and "eval" in sp_ev else sp_ev
    tr_txt = {norm(user_text(r["messages"])) for r in tr_rows}
    ev_txt = [norm(user_text(r["messages"])) for r in ev_rows]
    print(f"  split files: train={len(tr_rows)} eval={len(ev_rows)}; normalized user-text overlap: {sum(t in tr_txt for t in ev_txt)}")
    # feature caches actually used for training / val loss
    ev_set = set(ev_p)
    tr_set = set(tr_p)
    for split in ["train", "eval"]:
        paths = sorted(glob.glob(str(FEAT / d / f"{split}_shard*.pt")))
        n, in_eval, in_train = 0, 0, 0
        for p in paths:
            s = torch.load(p, weights_only=True, mmap=True)
            for row in s["rows"]:
                pt = tuple(row["prompt_token_ids"])
                n += 1
                in_eval += pt in ev_set
                in_train += pt in tr_set
        print(f"  feature cache {split}: {len(paths)} shards, {n} rows; prompts in eval set: {in_eval}; in train set: {in_train}")
    sys.stdout.flush()
