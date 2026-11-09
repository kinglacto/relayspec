import json, glob, os
os.chdir(os.path.expanduser("~/sd2_baseline"))
for d in ["gsm8k", "kicad", "nanocoder"]:
    for s in [42, 43, 44]:
        r = json.load(open(f"results/eda_{d}_seed{s}_eval.json"))
        rs = json.load(open(f"results/relayspec_{d}_seed{s}_eval.json"))
        ar = r.get("ar", {}).get("tokens_per_second")
        print(f"{d:9s} s{s} EDA {r['eda']['tokens_per_second']:7.2f}  RS {rs['relayspec']['tokens_per_second']:7.2f}  "
              f"unadapted {r['unadapted']['tokens_per_second']:7.2f}  AR {None if ar is None else round(ar, 2)}  "
              f"tokens EDA/unadapted {r['eda']['total_tokens']}/{r['unadapted']['total_tokens']}")
print("--- every AR measurement in results/ (4B targets)")
for f in sorted(glob.glob("results/*.json")):
    r = json.load(open(f))
    if "ar" in r and "8b" not in f:
        a = r["ar"]
        print(f"{os.path.basename(f):40s} AR mean {a['tokens_per_second']:.2f} pooled {a['pooled_tokens_per_second']:.2f} "
              f"tokens {a['total_tokens']} secs {a['total_seconds']:.0f}")
