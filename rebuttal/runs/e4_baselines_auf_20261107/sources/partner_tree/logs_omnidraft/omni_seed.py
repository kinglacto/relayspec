import json, os
os.chdir(os.path.expanduser("~/sd2_baseline"))
print("task|seed|unadapted_tps|omni_tps|pooled_tps|x_unadapted|x_AR|AR_tps|tau|unadapted_tau|tokens|seconds|verif_steps|lat_unad|lat_omni|fit2gpu_s|fit1gpu_s|params")
for d in ["gsm8k", "kicad", "nanocoder"]:
    ar = json.load(open(f"results/{d}_seed42_kl_eval.json"))["ar"]["tokens_per_second"]
    for s in [42, 43, 44]:
        r = json.load(open(f"results/omnidraft_{d}_seed{s}_eval.json"))
        o, u, l = r["omnidraft"], r["unadapted"], r["draft_latency_ms"]
        f2 = json.load(open(f"modules_omnidraft/{d}/timing2gpu_seed{s}/summary.json"))
        f1 = json.load(open(f"modules_omnidraft/{d}/seed{s}/summary.json"))
        print(f"{d}|{s}|{u['tokens_per_second']:.2f}|{o['tokens_per_second']:.2f}|{o['pooled_tokens_per_second']:.2f}|"
              f"{o['speedup_vs_unadapted']:.3f}|{o['tokens_per_second']/ar:.2f}|{ar:.2f}|{o['tau']:.3f}|{u['tau']:.3f}|{o['total_tokens']}|"
              f"{o['total_seconds']:.1f}|{o['total_verification_steps']}|{l['unadapted']:.2f}|{l['omnidraft']:.2f}|"
              f"{f2['training_seconds']:.0f}|{f1['training_seconds']:.0f}|{f2['trainable_parameters']}")
