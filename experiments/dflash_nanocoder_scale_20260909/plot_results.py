"""Plot final verified throughput and fixed-prefix diagnostics; no GPU work."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent
s = json.loads((R / 'results/summary.json').read_text())
tags = ['initial', 'control', 'long', 'scale']
labels = ['Initial fit', 'More optimization', 'Longer rollouts', 'Expanded data']
colors = ['#64748b', '#2563eb', '#d97706', '#059669']
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)
for i, (tag, label, color) in enumerate(zip(tags, labels, colors)):
    v = s['results'][tag]
    lo, hi = v['ci95_vs_native']
    axes[0].errorbar(v['speedup_vs_native'], i,
                    xerr=[[v['speedup_vs_native'] - lo], [hi - v['speedup_vs_native']]],
                    fmt='o', color=color, capsize=4)
    p = json.loads((R / f"results/analysis_{'original' if tag == 'initial' else tag}.json").read_text())
    q = p['stats']['1.0']
    axes[1].scatter(q['ce'], q['mean_fixed_prefix_accepted_draft'], label=label, color=color)
native = p['stats']['0.0']
axes[1].scatter(native['ce'], native['mean_fixed_prefix_accepted_draft'],
                marker='x', color='black', label='Native')
axes[0].axvline(1, color='black', linestyle='--', linewidth=1)
axes[0].axvline(1.10, color='#b91c1c', linestyle=':', linewidth=1)
axes[0].set_yticks(range(len(labels)), labels)
axes[0].invert_yaxis()
axes[0].set_xlabel('Speed relative to native DFlash (×)')
axes[0].set_title('Live decoding: paired-prompt 95% intervals')
axes[1].set_xlabel('Fixed-prefix token cross-entropy (lower is better)')
axes[1].set_ylabel('Mean accepted draft tokens (no verifier bonus)')
axes[1].set_title('Loss versus consecutive token agreement')
axes[1].legend(fontsize=8)
for ax in axes:
    ax.grid(alpha=.15)
    ax.spines[['top', 'right']].set_visible(False)
fig.savefig(R / 'results/scaling_summary.png', dpi=180)
fig.savefig(R / 'results/scaling_summary.pdf')
