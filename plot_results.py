"""Plot the reproduced Figures 4-6 data; no model imports or fitting."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def ci(g, metric):
    p = g.groupby(['site', 'record'])[metric].mean().reset_index()
    rng = np.random.default_rng(20261128)
    values = np.zeros(10000)
    for _, h in p.groupby('site'):
        x = h[metric].to_numpy()
        values += x[rng.integers(0, len(x), (10000, len(x)))].sum(1)
    low, high = np.quantile(values/len(p), [.025, .975])
    return p[metric].mean(), low, high


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--results', type=Path, default=Path('outputs/reproduced'))
    p.add_argument('--output', type=Path, default=Path('outputs/plots'))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9,
                         'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    d = pd.read_csv(a.results/'calibration_scan_records.csv')
    d = d[(d.scheme == 'legacy_nested') & (d.condition == 'nuisance_shift') &
          (d.energy_db == 5) & d.method.isin(['proposed', 'pd_cnn'])]
    fig, axes = plt.subplots(2, 2, figsize=(8, 4.5), constrained_layout=True)
    plotted = []
    for column, key in enumerate(('N', 'alpha')):
        q = d[(d.alpha == .05) & (d.N >= 32)] if key == 'N' else d[(d.N == 128) & (d.alpha >= .01)]
        for row, metric in enumerate(('retention', 'fpr')):
            ax = axes[row, column]
            for method, color, marker in [('proposed', '#245880', 'o'), ('pd_cnn', '#80512f', 's')]:
                vals = []
                for x, g in q[q.method == method].groupby(key):
                    mean, lo, hi = ci(g, metric)
                    vals.append((x, mean, lo, hi))
                    plotted.append(dict(sweep=key, method=method, metric=metric, x=x, mean=mean, low=lo, high=hi))
                v = np.array(vals)
                ax.plot(v[:, 0], v[:, 1]*100, marker=marker, color=color, label=method)
                ax.fill_between(v[:, 0], v[:, 2]*100, v[:, 3]*100, color=color, alpha=.1)
            ax.set(xlabel=key, ylabel=metric+' (%)')
            if key == 'N':
                ax.set_xscale('log', base=2)
    axes[0, 0].legend(frameon=False)
    fig.savefig(a.output/'figure4_calibration.pdf')
    plt.close(fig)
    pd.DataFrame(plotted).to_csv(a.output/'figure4_plotted_values.csv', index=False)
    v = pd.read_csv(a.results/'figure5_parent_values.csv')
    fig, ax = plt.subplots(figsize=(4.8, 3.6), constrained_layout=True)
    for _, r in v.iterrows():
        ax.plot([0, 1], r[['original', 'other_record']], '-o', lw=.7, color='#8b969e', ms=3)
    ax.plot([0, 1], v[['original', 'other_record']].mean(), 'D', color='#245880')
    ax.set(xticks=[0, 1], xticklabels=['Matched local references', 'Other same-site references'],
           ylim=(0, 1.02), ylabel='Within-record AUC')
    fig.savefig(a.output/'figure5_reference_replacement.pdf')
    plt.close(fig)
    v = pd.read_csv(a.results/'reference_timing_intervals.csv')
    fig, ax = plt.subplots(figsize=(4.8, 3.6), constrained_layout=True)
    for metric, color in [('retention', '#245880'), ('fpr', '#7c8790')]:
        q = v[v.metric == metric].sort_values('offset')
        ax.errorbar(np.arange(7), 100*q['mean'],
                    yerr=[100*(q['mean']-q.low), 100*(q.high-q['mean'])],
                    fmt='o:', color=color, label=metric, capsize=2)
    ax.set(xticks=np.arange(7), xticklabels=['-800', '-200', '-50', '0', '50', '200', '800'],
           xlabel='Reference offset (ns)', ylabel='Candidates admitted (%)', ylim=(0, 103))
    ax.legend(frameon=False)
    fig.savefig(a.output/'figure6_reference_timing.pdf')
    plt.close(fig)
    print('Reproduced Figures 4-6 trend plots and figure4_plotted_values.csv')


if __name__ == '__main__':
    main()
