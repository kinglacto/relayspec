import json
import glob

print("=== RelaySpec results (vs unadapted / vs AR) ===")
for dom in ["gsm8k", "kicad", "nanocoder", "gsm8k_8b", "codealpaca_8b"]:
    for seed in [42, 43, 44]:
        p = f"results/relayspec_{dom}_seed{seed}_eval.json"
        try:
            d = json.load(open(p))
        except FileNotFoundError:
            continue
        rs = d["relayspec"]
        print(f"{dom:16s} seed{seed}  tau={rs['tau']:.3f}  tps={rs['tokens_per_second']:.2f}  "
              f"vs_unadapted={rs.get('speedup_vs_unadapted', 0):.3f}x  vs_ar={rs.get('speedup_vs_ar', 0):.3f}x")

print()
print("=== RelaySpec training summaries (time/memory) ===")
for p in sorted(glob.glob("modules_relayspec/*/seed*/summary.json")):
    s = json.load(open(p))
    print(f"{s['domain']:16s} seed{s['seed']}  {s['training_seconds']:.1f}s  "
          f"gpu_hours={s['training_gpu_hours']:.3f}  peak_mb_rank0={s['peak_cuda_bytes_rank0']/2**20:.0f}  "
          f"trainable_params={s['trainable_parameters']}")

print()
print("=== SD2 8B results (vs unadapted / vs AR) for comparison ===")
for dom in ["gsm8k_8b", "codealpaca_8b"]:
    for seed in [42, 43, 44]:
        p = f"results/{dom}_seed{seed}_eval.json"
        try:
            d = json.load(open(p))
        except FileNotFoundError:
            continue
        sd = d["sd2_steered"]
        print(f"{dom:16s} seed{seed}  tau={sd['tau']:.3f}  tps={sd['tokens_per_second']:.2f}  "
              f"vs_unadapted={sd.get('speedup_vs_unadapted', 0):.3f}x  vs_ar={sd.get('speedup_vs_ar', 0):.3f}x")
