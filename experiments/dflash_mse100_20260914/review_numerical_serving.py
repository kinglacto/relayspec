"""Compare saved numerical diagnostics; never authorize a full serving run."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", choices=["eager_diagnostic_serving", "graph_diagnostic_serving"], required=True)
    args = parser.parse_args()
    data, sources, problems = {}, {}, []
    for path in (ROOT / "results").glob(f"node*/dflash_mse100_20260914/{args.folder}/*.json"):
        value = json.loads(path.read_text())
        if not value.get("complete"):
            continue
        key = value["method"], value["clients"]
        assert key not in data, f"Duplicate diagnostic: {key}"
        assert value["preflight"] and value["diagnostic_only"]
        assert value["batch_invariant"] and value["compilation_mode"] == 0
        assert len(value["rows"]) == max(4, value["clients"])
        assert len({r["id"] for r in value["rows"]}) == len(value["rows"])
        data[key] = value
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        for row in value["rows"]:
            assert len(row["output_ids"]) == len(row["logprobs"])
            for pos, (token, probs) in enumerate(zip(row["output_ids"], row["logprobs"])):
                assert str(token) in probs
                if abs(probs[str(token)]["logprob"] - max(v["logprob"] for v in probs.values())) > 1e-6:
                    problems.append(dict(method=key[0], clients=key[1], id=row["id"], position=pos,
                                         issue="Emitted token below recorded target maximum"))
    comparisons, disagreements = [], []
    for (method, clients), value in sorted(data.items()):
        if method == "ar" or ("ar", clients) not in data:
            continue
        reference = data["ar", clients]
        assert value["contract_sha256"] == reference["contract_sha256"]
        ar = {r["id"]: r for r in reference["rows"]}
        assert set(ar) == {r["id"] for r in value["rows"]}
        exact = 0
        for row in value["rows"]:
            other = ar[row["id"]]
            a, b = other["output_ids"], row["output_ids"]
            if a == b:
                exact += 1
                continue
            pos = next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), min(len(a), len(b)))
            event = dict(method=method, clients=clients, id=row["id"], position=pos,
                         ar_length=len(a), spec_length=len(b), manual_review_required=True)
            for name, item in [("ar", other), ("spec", row)]:
                event[name + "_token"] = item["output_ids"][pos] if pos < len(item["output_ids"]) else None
                event[name + "_top"] = sorted(item["logprobs"][pos].items(), key=lambda x: -x[1]["logprob"])[:5] if pos < len(item["logprobs"]) else []
            disagreements.append(event)
        comparisons.append(dict(method=method, clients=clients, exact_outputs=exact, requests=len(value["rows"])))
    result = dict(folder=args.folder, completed_configurations=len(data), comparisons=comparisons,
                  disagreements=disagreements, target_max_problems=problems, source_sha256=sources,
                  full_serving_approved=False,
                  limitation="Small instrumented cohorts only; no long-output, malformed-input or uninstrumented performance approval.")
    output = ROOT / "validation" / (args.folder + "_review.json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"completed_configurations": len(data), "comparisons": comparisons,
                      "disagreements": len(disagreements), "target_max_problems": len(problems)}))


if __name__ == "__main__":
    main()
