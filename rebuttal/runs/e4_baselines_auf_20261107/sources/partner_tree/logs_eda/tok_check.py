import json, os
os.chdir(os.path.expanduser("~/sd2_baseline"))
arms = {"unadapted": ("{d}_seed{s}_eval.json", "unadapted"), "relayspec": ("relayspec_{d}_seed{s}_eval.json", "relayspec"),
        "sd2_auf": ("{d}_seed{s}_eval.json", "sd2_steered"), "sd2_kl": ("{d}_seed{s}_kl_eval.json", "sd2_kl_steered"),
        "sd2_full": ("{d}_seed{s}_kl_full_eval.json", "sd2_kl_steered_full"), "eda": ("eda_{d}_seed{s}_eval.json", "eda"),
        "omnidraft": ("omnidraft_{d}_seed{s}_eval.json", "omnidraft")}
for d in ["gsm8k", "nanocoder", "kicad"]:
    ar = json.load(open(f"results/{d}_seed42_kl_eval.json"))["ar"]["total_tokens"]
    counts = {}
    for a, (pat, key) in arms.items():
        for s in [42, 43, 44]:
            f = "results/" + pat.format(d=d, s=s)
            if os.path.exists(f):
                counts.setdefault(json.load(open(f))[key]["total_tokens"], set()).add(a)
    print(f"{d:9s} AR tokens {ar:7d} | speculative totals: " + "; ".join(f"{t} ({len(v)} methods)" for t, v in counts.items()))
