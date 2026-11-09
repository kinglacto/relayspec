"""Build the SD^2-steered frozen DFlash drafter + OnlineDFlashModel wrapper,
mirroring experiments/dflash_auf_scaling_20260912/model.py's build() shape
(same wrapper config: mask_token_id, block_size 16, sdpa backend, dflash
loss_type) but with the steering module installed instead of RelaySpec's
per-stream maps. Supports both the primary Qwen3-4B targets (gsm8k, kicad,
nanocoder) and the Qwen3-8B stretch targets (gsm8k_8b, codealpaca_8b), which
have a different drafter hidden width (4096 vs 2560) and live entirely under
mukund.hebbar's own paths (weights copied once from yashas's read-only
scratch cache, not read from there at run time).
"""
import json
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path.home() / "sd2_baseline"
ROOT_8B = Path("/tmp/mukund.hebbar/sd2_8b")
sys.path.insert(0, str(ROOT / "SpecForge"))
sys.path.insert(0, str(ROOT))

from steering import install_sd2_steering  # noqa: E402
from relayspec import install_relayspec_maps  # noqa: E402
from eda import install_eda_experts  # noqa: E402
from omnidraft import install_omnidraft_lora  # noqa: E402
import objectives_auf  # noqa: E402
import objectives_kl  # noqa: E402

TARGET_HIDDEN_FEATURES = Path("/tmp/mukund.hebbar/sd2_target_hidden")

DOMAIN_CFG = {
    "gsm8k": dict(size="4b", draft=ROOT / "model_staging/dflash_qwen3_4b/draft",
                  target=ROOT / "model_staging/dflash_qwen3_4b/target",
                  features=Path("/tmp/mukund.hebbar/sd2_features")),
    "kicad": dict(size="4b", draft=ROOT / "model_staging/dflash_qwen3_4b/draft",
                  target=ROOT / "model_staging/dflash_qwen3_4b/target",
                  features=Path("/tmp/mukund.hebbar/sd2_features")),
    "nanocoder": dict(size="4b", draft=ROOT / "model_staging/dflash_qwen3_4b/draft",
                       target=ROOT / "model_staging/dflash_qwen3_4b/target",
                       features=Path("/tmp/mukund.hebbar/sd2_features")),
    "gsm8k_8b": dict(size="8b", draft=ROOT_8B / "model_staging/dflash_qwen3_8b/draft",
                      target=ROOT_8B / "model_staging/dflash_qwen3_8b/target",
                      features=ROOT_8B / "sd2_features_8b"),
    "codealpaca_8b": dict(size="8b", draft=ROOT_8B / "model_staging/dflash_qwen3_8b/draft",
                           target=ROOT_8B / "model_staging/dflash_qwen3_8b/target",
                           features=ROOT_8B / "sd2_features_8b"),
}


def build(domain: str, num_anchors: int = 32, method: str = "sd2", objective: str = "auf",
          train_drafter: bool = False):
    """method: "sd2" installs the SD^2 steering-bias baseline (steering.py);
    "relayspec" installs RelaySpec's own per-stream maps (relayspec.py).
    objective: "auf" (stopgrad first-failure hard-label CE) or "kl" (dense
    forward KL to the target's own distribution, SD^2's native loss --
    requires the target-hidden feature cache, see load_target_hidden_shards).
    Both methods share the same frozen draft/target loading and 5-tap
    feature caches; only the objective differs in what else it needs.

    train_drafter: SD^2's own main method fine-tunes the drafter body
    jointly with the steering matrices rather than freezing it (the paper
    reports unfreezing is consistently better than steering alone). When
    True, the drafter is cast to FP32 master weights and unfrozen -- same
    mixed-precision convention (FP32 trainables + bf16 autocast forward)
    already used for the steering module and RelaySpec's maps. Only
    meaningful with method="sd2"; RelaySpec's own LoRA-target arm stays
    frozen-drafter (its contribution is the maps, not a fine-tune ablation).
    """
    from transformers import Qwen3Config
    from specforge.modeling.draft.dflash import DFlashDraftModel
    from specforge.algorithms.common.dflash_family_model import OnlineDFlashModel

    cfg_paths = DOMAIN_CFG[domain]
    draft_path, target_path = cfg_paths["draft"], cfg_paths["target"]

    cfg = Qwen3Config.from_pretrained(draft_path)
    cfg._attn_implementation = "sdpa"
    draft = DFlashDraftModel(cfg).to(dtype=torch.bfloat16)
    draft.load_state_dict(load_file(draft_path / "model.safetensors"), strict=True)
    if train_drafter:
        draft = draft.to(dtype=torch.float32)
        draft.requires_grad_(True)
    else:
        draft.requires_grad_(False)

    idx = json.loads((target_path / "model.safetensors.index.json").read_text())["weight_map"]
    from safetensors import safe_open
    with safe_open(target_path / idx["model.embed_tokens.weight"], framework="pt") as f:
        embed_weight = f.get_tensor("model.embed_tokens.weight")
    embed = torch.nn.Embedding.from_pretrained(embed_weight, freeze=True)
    head = torch.nn.Linear(embed_weight.shape[1], embed_weight.shape[0], bias=False, dtype=embed_weight.dtype)
    if "lm_head.weight" in idx:
        # Untied embeddings (e.g. Qwen3-8B): the output head is a distinct
        # matrix from the input embedding and must be loaded separately --
        # reusing embed.weight here silently computes garbage logits (the
        # AUF objective then starts at ~ln(vocab_size), i.e. uniform-random,
        # and any trained correction fitted against it corrupts a good
        # drafter at eval time, where the real head IS used).
        with safe_open(target_path / idx["lm_head.weight"], framework="pt") as f:
            head_weight = f.get_tensor("lm_head.weight")
        head.weight = torch.nn.Parameter(head_weight, requires_grad=False)
    else:
        # Tied embeddings (e.g. Qwen3-4B): the head IS the embedding matrix.
        head.weight = embed.weight

    wrapper = OnlineDFlashModel(
        draft, head, embed, mask_token_id=151669, block_size=16,
        attention_backend="sdpa", num_anchors=num_anchors, loss_decay_gamma=None,
        objective_chunk_blocks=2, loss_type="dflash",
    )
    if method == "sd2":
        trainable = install_sd2_steering(draft, wrapper=wrapper, ffn_dim=cfg.intermediate_size, dr=cfg.hidden_size)
    elif method == "relayspec":
        # LoRA-target scenario only: dt == dr (same-width target), identity init (paper section 3.2).
        trainable = install_relayspec_maps(draft, dr=cfg.hidden_size, dt=cfg.hidden_size, k=5)
    elif method == "eda":
        # EDA baseline: private SwiGLU expert added to every frozen drafter FFN (eda.py).
        trainable = install_eda_experts(draft, hidden_size=cfg.hidden_size)
    elif method == "omnidraft":
        # OmniDraft baseline: rank-32 LoRA on every drafter attention/MLP projection (omnidraft.py).
        trainable = install_omnidraft_lora(draft)
    else:
        raise ValueError(f"unknown method {method!r}")
    if objective == "auf":
        objectives_auf.configure(wrapper, "auf")
    elif objective in ("kl", "rkl"):
        objectives_kl.configure(wrapper, objective)
    else:
        raise ValueError(f"unknown objective {objective!r}")
    return wrapper.cuda(), trainable


def export(trainable, dst: Path, method: str = "sd2"):
    dst.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().to(dtype=torch.float32, device="cpu").contiguous()
             for k, v in trainable.state_dict().items()}
    filename = {"sd2": "steering.pt", "relayspec": "maps.pt", "eda": "experts.pt"}[method]
    torch.save(state, dst / filename)


def export_drafter(wrapper, dst: Path):
    """Save the fine-tuned drafter body (SD^2 full method only). Always a
    sibling file (drafter.pt) next to steering.pt in the same seed dir --
    never touches the steering.pt/maps.pt path itself.

    install_sd2_steering() attaches `steering` as a submodule of
    draft_model, so draft_model.state_dict() also carries its 4
    "steering.*" tensors alongside the drafter's own weights -- those are
    already captured by export()/steering.pt, so exclude them here to keep
    drafter.pt strictly the drafter's own architecture (a strict reload
    into a fresh, steering-less DFlashDraftModel otherwise fails)."""
    dst.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
             for k, v in wrapper.draft_model.state_dict().items()
             if not k.startswith("steering.")}
    torch.save(state, dst / "drafter.pt")


def feature_dim(domain: str) -> int:
    """5 taps concatenated at the drafter/target hidden width (12,800 for
    Qwen3-4B's 2560, 20,480 for Qwen3-8B's 4096)."""
    from transformers import Qwen3Config
    cfg = Qwen3Config.from_pretrained(DOMAIN_CFG[domain]["draft"])
    return 5 * cfg.hidden_size


def load_feature_shards(domain: str, split: str = "train"):
    features_dir = DOMAIN_CFG[domain]["features"] / domain
    paths = sorted(features_dir.glob(f"{split}_shard*.pt"))
    items = []
    for p in paths:
        s = torch.load(p, weights_only=True, mmap=True)
        for i, row in enumerate(s["rows"]):
            items.append({"path": str(p), "row": i, "length": len(row["full_ids"]),
                          "group_id": row["group_id"]})
    return items


def build_target_hidden_index(domain: str, split: str = "train"):
    """Map group_id -> (shard_path, row_idx) for the target-hidden cache.

    Deliberately NOT filename/shard-position matching against the 5-tap
    cache: the two caches are only guaranteed row-aligned when extracted by
    the *same* extract_features.py invocation (same --worker/--workers, same
    shard boundaries). That holds for gsm8k/nanocoder (both caches built
    together this pass) but NOT for kicad, whose existing 5-tap cache used
    the old single-process shard numbering while its target-hidden cache
    (built separately, --target-hidden-only) used 4-way worker sharding --
    different shard files, different row groupings entirely. group_id is
    stable across both (both trace back to the same data/responses/*.json
    row), so indexing by it is correct regardless of how either cache
    happens to be sharded.
    """
    features_dir = TARGET_HIDDEN_FEATURES / domain
    paths = sorted(features_dir.glob(f"{split}_shard*.pt"))
    index = {}
    for p in paths:
        s = torch.load(p, weights_only=True, mmap=True)
        for i, row in enumerate(s["rows"]):
            index[row["group_id"]] = (str(p), i)
    return index
