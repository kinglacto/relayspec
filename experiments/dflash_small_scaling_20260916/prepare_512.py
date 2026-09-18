"""Add the nested 512-example point without changing cached data or recipes."""
import argparse
import copy
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DOMAINS = ("math", "kicad", "nanocoder")


def write_phase1(domain: str) -> None:
    setup = ROOT / "p1" / "setup"
    source = json.loads((setup / f"{domain}_1024.json").read_text())
    smaller = json.loads((setup / f"{domain}_128.json").read_text())
    assert len(source["items"]) == 1024
    assert source["items"][:128] == smaller["items"]
    chosen = source["items"][:512]
    assert len({item["id"] for item in chosen}) == 512
    result = copy.deepcopy(source)
    result["items"] = chosen
    result["presentations"] = result["unique_examples"] = 512
    assert result["response_cap"] == source["response_cap"]
    (setup / f"{domain}_512.json").write_text(json.dumps(result, indent=2) + "\n")
    print(domain, "512 nested examples, source cap", result["response_cap"])


def write_phase2() -> None:
    path = ROOT / "manifest.json"
    manifest = json.loads(path.read_text())
    source = next(row for row in manifest["fits"] if row["id"] == "T1_small_mse25_n128_e3")
    name = "T1_small_mse25_n512_e3"
    assert all(row["id"] != name for row in manifest["fits"])
    result = copy.deepcopy(source)
    result["id"] = name
    result["recipe"]["examples"] = 512
    manifest["fits"].append(result)
    manifest["fits"].sort(key=lambda row: row["recipe"]["examples"])
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("T1", name, "25% prompt+response MSE")


parser = argparse.ArgumentParser()
parser.add_argument("--domain", choices=DOMAINS)
parser.add_argument("--all", action="store_true")
args = parser.parse_args()
assert args.domain or args.all
if args.all:
    for domain in DOMAINS:
        write_phase1(domain)
    write_phase2()
else:
    write_phase1(args.domain)
