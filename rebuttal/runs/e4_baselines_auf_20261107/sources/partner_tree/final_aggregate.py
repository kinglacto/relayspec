import json
import statistics as st

DOMAINS = ["gsm8k", "kicad", "nanocoder"]
SEEDS = [42, 43, 44]


def summarize(vals):
    return {"mean": st.mean(vals), "min": min(vals), "max": max(vals)}


print("=== Reference (AR / unadapted) ===")
ref = {}
for dom in DOMAINS:
    d = json.load(open(f"results/{dom}_seed42_eval.json"))
    if "ar" in d:
        ar_tps = d["ar"]["tokens_per_second"]
    else:
        # kicad_seed42_eval.json predates AR caching; the KL eval run (this
        # session) recomputed AR fresh and wrote it to the *_kl file.
        ar_tps = json.load(open(f"results/{dom}_seed42_kl_eval.json"))["ar"]["tokens_per_second"]
    un = d["unadapted"]
    ref[dom] = {"ar_tps": ar_tps, "unadapted_tau": un["tau"], "unadapted_vs_ar": un.get("speedup_vs_ar")}
    print(f"{dom:10s} AR={ar_tps:6.2f} tok/s  unadapted_tau={un['tau']:.3f}  unadapted_vs_ar={un.get('speedup_vs_ar', 0):.3f}x")

print()
print("=== Unified: RelaySpec+AUF / SD2+AUF / SD2+KL, vs unadapted, vs AR ===")
rows = {}
for dom in DOMAINS:
    rows[dom] = {}
    for label, prefix, key in [
        ("RelaySpec+AUF", "relayspec_{d}_seed{s}_eval.json", "relayspec"),
        ("SD2+AUF", "{d}_seed{s}_eval.json", "sd2_steered"),
        ("SD2+KL", "{d}_seed{s}_kl_eval.json", "sd2_kl_steered"),
    ]:
        taus, vs_un, vs_ar = [], [], []
        for s in SEEDS:
            fn = prefix.format(d=dom, s=s)
            d = json.load(open(f"results/{fn}"))
            r = d[key]
            taus.append(r["tau"])
            vs_un.append(r["speedup_vs_unadapted"])
            if "speedup_vs_ar" in r:
                vs_ar.append(r["speedup_vs_ar"])
        rows[dom][label] = {
            "tau": summarize(taus),
            "vs_unadapted": summarize(vs_un),
            "vs_ar": summarize(vs_ar) if vs_ar else None,
        }

for dom in DOMAINS:
    print(f"--- {dom} ---")
    for label in ["RelaySpec+AUF", "SD2+AUF", "SD2+KL"]:
        r = rows[dom][label]
        vs_ar_str = f"{r['vs_ar']['mean']:.3f}x ({r['vs_ar']['min']:.3f}-{r['vs_ar']['max']:.3f})" if r["vs_ar"] else "n/a"
        print(f"  {label:15s} tau={r['tau']['mean']:.3f} ({r['tau']['min']:.3f}-{r['tau']['max']:.3f})  "
              f"vs_unadapted={r['vs_unadapted']['mean']:.3f}x ({r['vs_unadapted']['min']:.3f}-{r['vs_unadapted']['max']:.3f})  "
              f"vs_ar={vs_ar_str}")

print()
print("=== HM (harmonic mean of vs_unadapted across gsm8k/kicad/nanocoder) ===")
for label in ["RelaySpec+AUF", "SD2+AUF", "SD2+KL"]:
    means = [rows[d][label]["vs_unadapted"]["mean"] for d in DOMAINS]
    hm = len(means) / sum(1 / m for m in means)
    print(f"  {label:15s} HM={hm:.3f}x   (per-domain means: {[round(m,3) for m in means]})")

print()
print("=== Training cost/memory ===")
for method, obj, pattern in [
    ("SD2", "AUF", "modules/{d}/seed{s}/summary.json"),
    ("SD2", "KL", "modules/{d}/seed{s}_kl/summary.json"),
    ("RelaySpec", "AUF", "modules_relayspec/{d}/seed{s}/summary.json"),
]:
    for dom in DOMAINS:
        secs, mems, params = [], [], None
        for s in SEEDS:
            try:
                summ = json.load(open(pattern.format(d=dom, s=s)))
            except FileNotFoundError:
                continue
            secs.append(summ["training_seconds"])
            mems.append(summ.get("peak_cuda_mb_rank0", summ["peak_cuda_bytes_rank0"] / 2**20))
            params = summ["trainable_parameters"]
        if secs:
            print(f"  {method:10s} {obj:4s} {dom:10s} time={st.mean(secs):.0f}s ({min(secs):.0f}-{max(secs):.0f})  "
                  f"peak_mem={st.mean(mems):.0f}MB  params={params}")
