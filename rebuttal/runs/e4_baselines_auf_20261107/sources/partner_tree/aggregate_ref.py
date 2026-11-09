import json
for dom in ["gsm8k", "kicad", "nanocoder", "gsm8k_8b", "codealpaca_8b"]:
    p = f"results/{dom}_seed42_eval.json"
    d = json.load(open(p))
    ar = d.get("ar", {}).get("tokens_per_second", 0)
    un = d["unadapted"]
    print(dom, "AR_tps=", round(ar, 2), "unadapted_vs_ar=", un.get("speedup_vs_ar", 0), "unadapted_tau=", round(un["tau"], 3))
