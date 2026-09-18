"""Plot completed recipe comparisons without fitting curves or uncertainty claims."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/recipe_comparison.json"


def main():
    rows = json.loads(SOURCE.read_text())
    recipes = ["MSE 50%", "MSE 100%", "AUF", "DFlash decay CE"]
    tasks = ["math", "gsm", "code", "chat"]
    assert len(rows) == 8 and all(r["complete"] for r in rows)
    indexed = {(r["recipe"], r["examples"]): r for r in rows}
    assert set(indexed) == {(r, n) for r in recipes for n in [4096, 8192]}
    assert all(set(r["tasks"]) == set(tasks) for r in rows)
    colors = ["#0072B2", "#56B4E9", "#D55E00", "#009E73"]
    markers = ["o", "s", "^", "D"]
    output = ROOT / "results/figures"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharex=True)
    for j, task in enumerate(tasks):
        for recipe, color, marker in zip(recipes, colors, markers):
            pair = [indexed[recipe, n] for n in [4096, 8192]]
            for i, metric in enumerate(["speedup", "acceptance"]):
                axes[i, j].plot([4096, 8192], [r["tasks"][task][metric] for r in pair],
                                color=color, marker=marker, label=recipe)
        axes[0, j].set_title({"math": "MATH", "gsm": "GSM8K", "code": "Code", "chat": "Chat"}[task])
        axes[0, j].axhline(1, color="gray", linewidth=.8, linestyle="--")
        for ax in axes[:, j]:
            ax.set_xticks([4096, 8192], ["4,096", "8,192"])
            ax.grid(alpha=.2)
        axes[1, j].set_xlabel("Training examples")
    axes[0, 0].set_ylabel("Mean request TPS / native TPS")
    axes[1, 0].set_ylabel("Tokens emitted / verification")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.text(.5, .015, "128 prompts/task; 3 epochs. MSE LR 1e−3; AUF/decay LR 1e−4. Separate timing passes; no error bars available.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .92))
    for suffix in ["svg", "pdf"]:
        fig.savefig(output / f"recipe_scaling.{suffix}", bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for recipe, color, marker in zip(recipes, colors, markers):
        pair = [indexed[recipe, n] for n in [4096, 8192]]
        axes[0].plot([4096, 8192], [r["fit_seconds"] / 60 for r in pair], color=color, marker=marker, label=recipe)
        axes[1].plot([4096, 8192], [r["equal_workload_geomean_speedup"] for r in pair], color=color, marker=marker)
    axes[0].set_ylabel("Fit wall time (minutes)")
    axes[1].set_ylabel("Geometric mean TPS / native TPS")
    axes[1].axhline(1, color="gray", linewidth=.8, linestyle="--")
    for ax in axes:
        ax.set_xticks([4096, 8192], ["4,096", "8,192"])
        ax.set_xlabel("Training examples")
        ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.text(.5, .015, "Fit only: excludes extraction and evaluation. Geometric mean weights the four workloads equally.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, .89))
    for suffix in ["svg", "pdf"]:
        fig.savefig(output / f"recipe_cost.{suffix}", bbox_inches="tight")
    plt.close(fig)
    (output / "provenance.json").write_text(json.dumps({
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cohorts": 32,
        "caveats": ["Single measured timing pass per cell; no uncertainty estimates.",
                    "LR differs between MSE and token losses; not an isolated loss-only comparison.",
                    "4k MSE100 evaluated on node09, with node08 MSE50/native controls; both L40S.",
                    "Acceptance includes the correction/bonus token."]
    }, indent=2) + "\n")
    print("Wrote two figures in SVG and PDF with source provenance")


if __name__ == "__main__":
    main()
