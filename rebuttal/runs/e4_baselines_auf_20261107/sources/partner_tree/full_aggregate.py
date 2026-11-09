import json
import glob
import statistics as st

DOMAINS_4B = ["gsm8k", "kicad", "nanocoder"]
DOMAINS_8B = ["gsm8k_8b", "codealpaca_8b"]
ALL_DOMAINS = DOMAINS_4B + DOMAINS_8B
SEEDS = [42, 43, 44]

out = {"sd2": {}, "relayspec": {}, "training_sd2": {}, "training_relayspec": {}, "reference": {}}

for dom in ALL_DOMAINS:
    # reference (AR + unadapted) from the SD2-style result file, seed42
    p = f"results/{dom}_seed42_eval.json"
    d = json.load(open(p))
    ar_tps = d.get("ar", {}).get("tokens_per_second")
    un = d["unadapted"]
    out["reference"][dom] = {
        "ar_tps": ar_tps,
        "unadapted_tps": un["tokens_per_second"],
        "unadapted_tau": un["tau"],
        "unadapted_vs_ar": un.get("speedup_vs_ar"),
    }

    sd2_rows, rs_rows = [], []
    for seed in SEEDS:
        p1 = f"results/{dom}_seed{seed}_eval.json"
        d1 = json.load(open(p1))
        sd2 = d1["sd2_steered"]
        sd2_rows.append(sd2)

        p2 = f"results/relayspec_{dom}_seed{seed}_eval.json"
        d2 = json.load(open(p2))
        rs = d2["relayspec"]
        rs_rows.append(rs)

    def summarize(rows, key):
        vals = [r[key] for r in rows if key in r]
        return {"mean": st.mean(vals), "min": min(vals), "max": max(vals), "n": len(vals)} if vals else None

    out["sd2"][dom] = {
        "tau": summarize(sd2_rows, "tau"),
        "tps": summarize(sd2_rows, "tokens_per_second"),
        "vs_unadapted": summarize(sd2_rows, "speedup_vs_unadapted"),
        "vs_ar": summarize(sd2_rows, "speedup_vs_ar"),
    }
    out["relayspec"][dom] = {
        "tau": summarize(rs_rows, "tau"),
        "tps": summarize(rs_rows, "tokens_per_second"),
        "vs_unadapted": summarize(rs_rows, "speedup_vs_unadapted"),
        "vs_ar": summarize(rs_rows, "speedup_vs_ar"),
    }

    # training summaries
    sd2_train, rs_train = [], []
    for seed in SEEDS:
        p3 = f"modules/{dom}/seed{seed}/summary.json"
        try:
            sd2_train.append(json.load(open(p3)))
        except FileNotFoundError:
            pass
        p4 = f"modules_relayspec/{dom}/seed{seed}/summary.json"
        try:
            rs_train.append(json.load(open(p4)))
        except FileNotFoundError:
            pass

    def train_summary(rows):
        if not rows:
            return None
        secs = [r["training_seconds"] for r in rows]
        gpuh = [r["training_gpu_hours"] for r in rows]
        mem = [r["peak_cuda_bytes_rank0"] / 2**20 for r in rows]
        return {
            "trainable_params": rows[0]["trainable_parameters"],
            "world_size": rows[0]["world_size"],
            "epochs": rows[0]["epochs"],
            "anchors": rows[0]["anchors_per_example"],
            "seconds_mean": st.mean(secs), "seconds_min": min(secs), "seconds_max": max(secs),
            "gpu_hours_mean": st.mean(gpuh),
            "peak_mb_rank0_mean": st.mean(mem),
            "n_seeds": len(rows),
        }

    out["training_sd2"][dom] = train_summary(sd2_train)
    out["training_relayspec"][dom] = train_summary(rs_train)

print(json.dumps(out, indent=2))
