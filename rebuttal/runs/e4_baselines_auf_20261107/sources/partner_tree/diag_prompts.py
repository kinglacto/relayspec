"""Decode the prompts we actually evaluated on, to compare against the
project's pinned GSM8K prompt contract."""
import json
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path.home() / "sd2_baseline"
tok = AutoTokenizer.from_pretrained(ROOT / "model_staging" / "dflash_qwen3_4b" / "target")

for dom in ["gsm8k", "nanocoder"]:
    p = ROOT / "data" / "responses" / f"{dom}_eval.json"
    rows = json.loads(p.read_text())
    print(f"===== {dom}: {len(rows)} eval rows =====")
    for i in (0, 1):
        ids = rows[i]["prompt_token_ids"]
        print(f"--- row {i} ({len(ids)} tokens) ---")
        print(repr(tok.decode(ids)))
        print()
