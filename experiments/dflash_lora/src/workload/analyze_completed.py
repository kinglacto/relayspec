"""Local analysis only: paired prompt bootstrap and verification-step survival curves."""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent


def main():
    audit = json.loads((R / 'validation/node06full_tokens.json').read_text())
    assert len(audit) == 20 and all(x['exact'] == 128 and not x['differences'] for x in audit.values())
    summary = json.loads((R / 'results/transfer.json').read_text())
    analyses = {}
    position_rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, (condition, variants) in zip(axes.flat, summary['results'].items()):
        def rows(variant):
            side = 'native' if variant == 'original' else 'mapped'
            data = json.loads((R / f'measurements/node06full_{condition}_{variant}/{side}.json').read_text())['rows']
            return {x['group_id']: x for x in data}
        baseline = rows('original')
        keys = sorted(baseline)
        bt = np.array([baseline[k]['seconds'] for k in keys])
        draws = np.random.default_rng(20260908).integers(0, 128, size=(10000, 128))
        analyses[condition] = {}
        for variant, result in variants.items():
            rr = rows(variant)
            assert sorted(rr) == keys
            times = np.array([rr[k]['seconds'] for k in keys])
            ratio = bt[draws].sum(axis=1) / times[draws].sum(axis=1)
            analyses[condition][variant] = {
                **result,
                'speedup_original_prompt_bootstrap_95': np.quantile(ratio, [.025, .975]).tolist(),
                'accepted_draft_tokens_per_step': result['acceptance'] - 1,
            }
            counts = result['accepted_by_position']
            steps = result['verification_iterations']
            assert counts[0] <= steps and all(a >= b for a, b in zip(counts, counts[1:]))
            # Distribution of accepted draft tokens (0..15), pooled over verification steps.
            hist = [steps - counts[0]] + [a - b for a, b in zip(counts, counts[1:])] + [counts[-1]]
            assert sum(hist) == steps
            assert sum(k * n for k, n in enumerate(hist)) == sum(counts)
            analyses[condition][variant]['accepted_length_histogram_0_to_15'] = hist
            for k, n in enumerate(counts, 1):
                position_rows.append([condition, variant, k, n, steps, n / steps])
            ax.plot(range(1, 16), np.array(counts) / steps, marker='.', label=variant)
        ax.set_title(condition.replace('_', ' / target: ', 1))
        ax.set_ylim(0, 1)
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel('Draft position k')
    for ax in axes[:, 0]:
        ax.set_ylabel('P(accepted length ≥ k)')
    fig.suptitle('DFlash acceptance survival, pooled verification steps (128 prompts each)')
    fig.tight_layout()
    for ext in ['svg', 'png']:
        fig.savefig(R / f'results/acceptance_positions.{ext}', dpi=180)
    plt.close(fig)
    with (R / 'results/acceptance_positions.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['condition', 'variant', 'position', 'accepted', 'verification_steps', 'survival_probability'])
        writer.writerows(position_rows)
    (R / 'results/analysis.json').write_text(json.dumps({
        'conditions': analyses,
        'bootstrap': '10,000 paired prompt resamples, seed20260908, ratio of summed latencies; conditional on this single timing trial, not a hardware-repeat interval.',
        'acceptance': 'tau = 1 + accepted draft tokens / verification iterations. Includes bonus token convention; terminal clipping can make emitted tokens/step differ.',
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
