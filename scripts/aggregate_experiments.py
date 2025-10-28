"""Aggregate experiment run summaries and (when available) per-step logs.

Creates:
 - results/experiments/combined_summary_<ts>.csv
 - results/experiments/combined_cum_rewards_<ts>.png

If per-step logs are empty, falls back to using summary.csv cum_reward values and plots a grouped bar chart (policy x model).
"""
import os
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results', 'experiments')
ROOT = os.path.abspath(ROOT)

def find_runs(root=ROOT):
    runs = []
    if not os.path.exists(root):
        return runs
    for name in os.listdir(root):
        p = os.path.join(root, name)
        if os.path.isdir(p) and name.startswith('run_'):
            runs.append(p)
    return sorted(runs)


def read_summary(run_path):
    f = os.path.join(run_path, 'summary.csv')
    if not os.path.exists(f):
        return None
    try:
        df = pd.read_csv(f)
        df['run'] = os.path.basename(run_path)
        return df
    except Exception:
        return None


def read_per_step(run_path):
    f = os.path.join(run_path, 'per_step_log.csv')
    if not os.path.exists(f):
        return None
    try:
        df = pd.read_csv(f)
        if df.empty:
            return None
        df['run'] = os.path.basename(run_path)
        return df
    except Exception:
        return None


def aggregate():
    runs = find_runs()
    summaries = []
    per_steps = []
    for r in runs:
        s = read_summary(r)
        if s is not None:
            summaries.append(s)
        p = read_per_step(r)
        if p is not None:
            per_steps.append(p)

    ts = int(time.time())
    out_dir = os.path.join(ROOT, f'combined_{ts}')
    os.makedirs(out_dir, exist_ok=True)

    combined_summary_path = os.path.join(out_dir, f'combined_summary_{ts}.csv')
    if summaries:
        all_s = pd.concat(summaries, ignore_index=True)
        all_s.to_csv(combined_summary_path, index=False)
    else:
        # create empty placeholder
        pd.DataFrame().to_csv(combined_summary_path)

    # Try to build cumulative traces from per-step logs
    if per_steps:
        all_p = pd.concat(per_steps, ignore_index=True)
        # compute cumulative reward traces per run/policy
        traces = {}
        for (run, policy), grp in all_p.groupby(['run', 'policy']):
            grp = grp.sort_values(['batch', 'user_in_batch']).reset_index(drop=True)
            y = grp['reward'].cumsum().values
            traces.setdefault(policy, {})[run] = y

        # plot traces per policy
        plt.figure(figsize=(12, 4 * len(traces)))
        for i, (policy, runs_dict) in enumerate(traces.items()):
            plt.subplot(len(traces), 1, i + 1)
            for run, y in runs_dict.items():
                x = np.arange(1, len(y) + 1)
                plt.plot(x, y, label=run)
            plt.title(f'Cumulative rewards - {policy}')
            plt.xlabel('Processed users')
            plt.ylabel('Cumulative rewards')
            plt.legend()
        plot_path = os.path.join(out_dir, f'combined_cum_rewards_{ts}.png')
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
    else:
        # fallback: use combined summary to plot grouped bar (policy x run) of cum_reward
        if summaries:
            all_s = pd.concat(summaries, ignore_index=True)
            pivot = all_s.pivot(index='policy', columns='run', values='cum_reward').fillna(0)
            ax = pivot.plot(kind='bar', figsize=(10, 6))
            ax.set_ylabel('Cumulative reward')
            ax.set_title('Cumulative reward by policy and run')
            plot_path = os.path.join(out_dir, f'combined_cum_rewards_{ts}.png')
            plt.tight_layout()
            plt.savefig(plot_path, dpi=150)
        else:
            plot_path = None

    return combined_summary_path, plot_path


if __name__ == '__main__':
    csv_path, plot_path = aggregate()
    print('Combined summary saved to', csv_path)
    if plot_path:
        print('Combined plot saved to', plot_path)
    else:
        print('No plot created (no data)')
