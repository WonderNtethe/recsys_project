import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'experiments'))

# find most recent combined_* folder
combined_dirs = sorted(glob.glob(os.path.join(ROOT, 'combined_*')), key=os.path.getmtime)
if not combined_dirs:
    print('No combined_* directories found under', ROOT)
    raise SystemExit(1)
latest = combined_dirs[-1]
# find combined_summary_*.csv
csvs = sorted(glob.glob(os.path.join(latest, 'combined_summary_*.csv')), key=os.path.getmtime)
if not csvs:
    print('No combined_summary CSV found in', latest)
    raise SystemExit(1)
summary_csv = csvs[-1]
print('Using summary CSV:', summary_csv)

df = pd.read_csv(summary_csv)
# expected columns: policy, steps, cum_reward, cum_regret, avg_reward, avg_regret, avg_novelty, avg_pop_rank, run?
# If 'run' column exists, keep it; otherwise, try to recover run from column names
if 'run' not in df.columns and 'run' in df.columns:
    pass

# Pivot table: index=policy, columns=run (if exists) or model column
if 'run' in df.columns:
    pivot_hr = df.pivot(index='policy', columns='run', values='avg_reward')
    pivot_nov = df.pivot(index='policy', columns='run', values='avg_novelty')
else:
    # If 'model' column exists (from earlier combined), pivot by model
    if 'model' in df.columns:
        pivot_hr = df.pivot(index='policy', columns='model', values='avg_reward')
        pivot_nov = df.pivot(index='policy', columns='model', values='avg_novelty')
    else:
        # fallback: aggregate by policy
        pivot_hr = df.groupby('policy')['avg_reward'].mean().to_frame().T
        pivot_nov = df.groupby('policy')['avg_novelty'].mean().to_frame().T

out_dir = latest
pivot_hr_path = os.path.join(out_dir, 'pivot_hr.csv')
pivot_nov_path = os.path.join(out_dir, 'pivot_nov.csv')
pivot_hr.to_csv(pivot_hr_path)
pivot_nov.to_csv(pivot_nov_path)
print('Saved pivot CSVs to', pivot_hr_path, pivot_nov_path)

# Plotting: two panels
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
# HR as percentages
if isinstance(pivot_hr, pd.DataFrame):
    pivot_hr_pct = pivot_hr * 100
    pivot_hr_pct.plot(kind='bar', ax=plt.gca())
    plt.ylabel('Hit Rate (%)')
    plt.title('Hit Rate (avg_reward) by policy and model/run')
else:
    plt.bar(pivot_hr.index, pivot_hr.values)

plt.subplot(1, 2, 2)
if isinstance(pivot_nov, pd.DataFrame):
    pivot_nov.plot(kind='bar', ax=plt.gca())
    plt.ylabel('Avg Novelty (bits)')
    plt.title('Novelty by policy and model/run')
else:
    plt.bar(pivot_nov.index, pivot_nov.values)

plt.tight_layout()
plot_path = os.path.join(out_dir, 'combined_hr_novelty.png')
plt.savefig(plot_path, dpi=150)
print('Saved combined plot to', plot_path)
