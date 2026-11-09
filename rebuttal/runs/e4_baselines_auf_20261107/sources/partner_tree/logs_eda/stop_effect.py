import json, os, statistics as st
os.chdir(os.path.expanduser("~/sd2_baseline"))
p = "results_v2/unadapted_nanocoder_seed42.json"
if not os.path.exists(p):
    print("no v2 unadapted nanocoder result"); raise SystemExit
new = {r["group_id"]: r for r in json.load(open(p))["result"]["rows"]}
old = {r["group_id"]: r for r in json.load(open("results/nanocoder_seed42_eval.json"))["unadapted"]["rows"]}
chg = [g for g in new if new[g]["tokens"] != old[g]["tokens"]]
print(f"prompts with different length: {len(chg)}/128; tokens old {sum(r['tokens'] for r in old.values())} new {sum(r['tokens'] for r in new.values())}")
def mean_tps(rows): return st.mean(r["tokens"] / r["seconds"] for r in rows.values())
def tau(rows): return sum(r["tokens"] for r in rows.values()) / sum(r["verification_steps"] for r in rows.values())
print(f"unadapted mean TPS old {mean_tps(old):.2f} new {mean_tps(new):.2f}; tau old {tau(old):.3f} new {tau(new):.3f}")
for g in chg[:10]:
    print(f"  group {g}: tokens {old[g]['tokens']} -> {new[g]['tokens']}, per-prompt tau {old[g]['tokens']/old[g]['verification_steps']:.2f} -> {new[g]['tokens']/new[g]['verification_steps']:.2f}")
# Same comparison on the unchanged prompts: timing noise only
same = [g for g in new if g not in chg]
print(f"unchanged prompts: mean TPS old {st.mean(old[g]['tokens']/old[g]['seconds'] for g in same):.2f} new {st.mean(new[g]['tokens']/new[g]['seconds'] for g in same):.2f}")
# Effect on a method ratio: recompute RelaySpec/OmniDraft mean TPS over prompts with the changed prompts removed (upper bound on tail influence)
for key, f in [("relayspec", "results/relayspec_nanocoder_seed42_eval.json"), ("omnidraft", "results/omnidraft_nanocoder_seed42_eval.json")]:
    m = {r["group_id"]: r for r in json.load(open(f))[key]["rows"]}
    allr = st.mean(m[g]["tokens"]/m[g]["seconds"] for g in m) / st.mean(old[g]["tokens"]/old[g]["seconds"] for g in old)
    sub = st.mean(m[g]["tokens"]/m[g]["seconds"] for g in same) / st.mean(old[g]["tokens"]/old[g]["seconds"] for g in same)
    print(f"{key}: x_unadapted all prompts {allr:.3f}, excluding changed prompts {sub:.3f}")
