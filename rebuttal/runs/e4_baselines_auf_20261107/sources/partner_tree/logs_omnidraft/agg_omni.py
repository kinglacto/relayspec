import json, os, statistics as st
os.chdir(os.path.expanduser("~/sd2_baseline"))
D, S = ["gsm8k", "kicad", "nanocoder"], [42, 43, 44]
arms = {"RelaySpec (AUF)": ("relayspec_{d}_seed{s}_eval.json", "relayspec", "modules_relayspec/{d}/seed{s}/summary.json"),
        "OmniDraft (LoRA r32, RKL)": ("omnidraft_{d}_seed{s}_eval.json", "omnidraft", "modules_omnidraft/{d}/timing2gpu_seed{s}/summary.json"),
        "SD2 + drafter FT (KL)": ("{d}_seed{s}_kl_full_eval.json", "sd2_kl_steered_full", None),
        "SD2 steering (AUF)": ("{d}_seed{s}_eval.json", "sd2_steered", None),
        "SD2 steering (KL)": ("{d}_seed{s}_kl_eval.json", "sd2_kl_steered", None)}
for a, (pat, key, summ) in arms.items():
    cells, per = [], []
    for d in D:
        x = [json.load(open("results/" + pat.format(d=d, s=s)))[key] for s in S]
        r = [v["speedup_vs_unadapted"] for v in x]; t = [v["tau"] for v in x]
        cells.append((st.mean(r), st.stdev(r), st.mean(t))); per.append((d, [round(v, 3) for v in r], [round(v, 3) for v in t]))
    hm = 3 / sum(1 / c[0] for c in cells)
    print(f"{a:28s} " + "  ".join(f"{d} {c[0]:.3f}±{c[1]:.3f} (tau {c[2]:.2f})" for d, c in zip(D, cells)) + f"  HM {hm:.3f}")
    if "Omni" in a:
        for p in per: print("   per-seed", p)
        for d in D:
            fs = [json.load(open(summ.format(d=d, s=s))) for s in S]
            print(f"   fit {d}: {[round(f['training_seconds']) for f in fs]} s on {fs[0]['world_size']} GPUs, params {fs[0]['trainable_parameters']}")
        lat = [json.load(open(pat.format(d=d, s=s).join(["results/", ""])))["draft_latency_ms"] for d in D for s in S]
        print("   draft latency ms: unadapted %.2f omnidraft %.2f" % (st.mean(l["unadapted"] for l in lat), st.mean(l["omnidraft"] for l in lat)))
        old = [json.load(open(f"results/omnidraft_6cpu/omnidraft_{d}_seed{s}_eval.json"))["omnidraft"]["speedup_vs_unadapted"] for d in D for s in S if os.path.exists(f"results/omnidraft_6cpu/omnidraft_{d}_seed{s}_eval.json")]
        print("   old 6-CPU ratios:", [round(v, 3) for v in old])
