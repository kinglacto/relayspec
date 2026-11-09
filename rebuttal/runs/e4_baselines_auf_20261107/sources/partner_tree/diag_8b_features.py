"""Pin down what the repackaged Qwen3-8B feature cache actually contains."""
import sys, time
from pathlib import Path
import torch

ROOT = Path.home() / "sd2_baseline"
ROOT_8B = Path("/tmp/mukund.hebbar/sd2_8b")
sys.path.insert(0, str(ROOT / "SpecForge"))
sys.path.insert(0, str(ROOT))

TARGET = ROOT_8B / "model_staging" / "dflash_qwen3_8b" / "target"
ADAPTER = ROOT_8B / "model_staging" / "adapters8b" / "gsm8k"
SHARD = ROOT_8B / "sd2_features_8b" / "gsm8k_8b" / "train_shard0000.pt"
TAP_LAYERS = [1, 9, 17, 25, 33]
USE_LORA = sys.argv[1] == "lora" if len(sys.argv) > 1 else True


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def rel(a, b):
    return ((a - b).float().norm() / (b.float().norm() + 1e-9)).item()


def main():
    from transformers import AutoModelForCausalLM
    from peft import PeftModel

    shard = torch.load(SHARD, weights_only=True, mmap=True)
    log(f"cache: {len(shard['rows'])} rows, feat0 {tuple(shard['features'][0].shape)}")

    m = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.bfloat16, attn_implementation="sdpa")
    if USE_LORA:
        m = PeftModel.from_pretrained(m, ADAPTER).merge_and_unload()
    m = m.to("cuda").eval()
    log(f"loaded model (lora={USE_LORA})")

    for r in range(2):
        row = shard["rows"][r]
        cached = shard["features"][r].cuda()
        ids = torch.tensor([row["full_ids"]], device="cuda")
        with torch.inference_mode():
            hs = m(ids, output_hidden_states=True, use_cache=False).hidden_states
        d = hs[0].shape[-1]
        log(f"--- row {r} len={ids.shape[1]} cached={tuple(cached.shape)} n_hidden={len(hs)} d={d}")

        for off in (0, 1, 2):
            if max(TAP_LAYERS) + off >= len(hs):
                continue
            f = torch.cat([hs[l + off][0] for l in TAP_LAYERS], dim=-1)
            log(f"   offset={off}: rel_err={rel(f, cached):.4f}")

        ours = torch.cat([hs[l + 1][0] for l in TAP_LAYERS], dim=-1)
        for s in (1, -1):
            a, b = (ours[:-s], cached[s:]) if s > 0 else (ours[-s:], cached[:s])
            log(f"   pos_shift={s:+d}: rel_err={rel(a, b):.4f}")

        log("   per-tap rel_err @offset1: " + " ".join(
            f"L{l}:{rel(hs[l+1][0], cached[:, i*d:(i+1)*d]):.3f}" for i, l in enumerate(TAP_LAYERS)))

        for i, l in enumerate(TAP_LAYERS):
            tgt = cached[:, i * d:(i + 1) * d]
            best = sorted(((rel(hs[j][0], tgt), j) for j in range(len(hs))))[:3]
            log(f"   cache tap{i} (expects L{l}) best match: " + ", ".join(f"hs[{j}]={e:.4f}" for e, j in best))


main()
