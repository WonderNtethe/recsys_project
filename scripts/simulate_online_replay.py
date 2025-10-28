"""Simulated online replay harness for comparing exploration policies.

This script replays RecBole `test_data` interactions sequentially and applies
policies (greedy, epsilon-greedy, UCB via MC-dropout) to recommend items.
It logs per-step rewards, novelty and popularity stats, cumulative reward, and
regret vs the greedy oracle.

Usage (PowerShell):
    python .\scripts\simulate_online_replay.py --model-ckpt saved_models\sasrec_yoochoose_full.pt --config configs\yoochoose_full_manual.yaml --policies greedy,epsilon,ucb --K 10 --max-steps 200

Outputs:
 - results/experiments/run_<ts>/per_step_log.csv
 - results/experiments/run_<ts>/summary.csv
 - results/experiments/run_<ts>/cumulative_rewards.png
"""

import os
import time
import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import init_seed, init_logger, get_model

# ensure project root is on sys.path so we can import src.* modules
import sys
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from src.eval_metrics import (
    build_item_popularity_from_dataloader,
    novelty_of_recs,
    avg_popularity_rank,
    coverage_of_recs,
)


def load_model_and_data(cfg_path, ckpt_path, data_root=None, device='cpu'):
    cfg = Config(config_file_list=[cfg_path])
    if data_root:
        cfg['data_path'] = data_root
    try:
        dataset_name = cfg['dataset']
    except Exception:
        dataset_name = None
    if dataset_name and data_root:
        candidate2 = os.path.join(data_root, dataset_name, f"{dataset_name}.inter")
        candidate1 = os.path.join(data_root, f"{dataset_name}.inter")
        if os.path.exists(candidate2):
            cfg['data_path'] = os.path.join(data_root, dataset_name)
        elif os.path.exists(candidate1):
            cfg['data_path'] = data_root
    try:
        cfg['device'] = device
    except Exception:
        pass
    init_logger(cfg)

    dataset = create_dataset(cfg)
    train_data, valid_data, test_data = data_preparation(cfg, dataset)

    model_cls = get_model(cfg['model'])
    model = model_cls(cfg, dataset).to(device)

    ck = torch.load(ckpt_path, map_location=device)
    if isinstance(ck, dict):
        if 'state_dict' in ck:
            sd = ck['state_dict']
        elif 'model_state_dict' in ck:
            sd = ck['model_state_dict']
        else:
            sd = ck
    else:
        sd = ck
    model.load_state_dict(sd)
    model.eval()

    return cfg, model, dataset, train_data, valid_data, test_data


def enable_mc_dropout(model):
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()


def mc_dropout_scores(model, interaction, T=8, device='cpu'):
    enable_mc_dropout(model)
    samples = []
    with torch.no_grad():
        for _ in range(T):
            sc = model.full_sort_predict(interaction)
            samples.append(sc.cpu().numpy())
    arr = np.stack(samples, axis=0)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    return mean, std


def adversarial_random_swap(nd_map, n_swaps=1, n_items=None):
    """Randomly replace the last item in sequence keys with random items (per sample).
    nd_map is the numpy mapping returned by Interaction.cpu().numpy() or dict-like.
    Returns a new mapping with swapped sequences.
    """
    new = dict(nd_map)
    seq_keys = ['item_seq', 'hist_item', 'item_list', 'item_id_list']
    for sk in seq_keys:
        if sk in new:
            arr = np.array(new[sk]).copy()
            B = arr.shape[0]
            if n_items is None:
                # try to infer n_items from max+1
                n_items = int(arr.max()) + 1 if arr.size else 0
            for i in range(B):
                for _ in range(n_swaps):
                    rnd = int(np.random.randint(0, max(1, n_items)))
                    arr[i, -1] = rnd
            new[sk] = arr
            return new
    # if no sequence key found, return original
    return new


def adversarial_targeted_replace(nd_map, model, true_items, n_samples=16, device='cpu'):
    """For each sample in nd_map, sample n_samples candidate replacements for the last seq item,
    pick the replacement that most reduces the model score for the true item (approx targeted).
    Returns a new mapping with chosen replacements applied.
    NOTE: This is an expensive operation since it requires multiple forward passes; use small n_samples.
    """
    new = dict(nd_map)
    seq_keys = ['item_seq', 'hist_item', 'item_list', 'item_id_list']
    for sk in seq_keys:
        if sk in new:
            seq = np.array(new[sk]).copy()
            B = seq.shape[0]
            # prepare candidate samples for each i
            for i in range(B):
                best_candidate = seq[i, -1]
                best_drop = 0.0
                # original mapping score for true item
                # we'll compute scores for candidate-replaced sequences and compare true item score
                cand_ids = np.random.randint(0, max(1, int(seq.max()) + 1), size=n_samples)
                for cand in cand_ids:
                    seq_copy = seq.copy()
                    seq_copy[i, -1] = int(cand)
                    probe = dict(new)
                    probe[sk] = seq_copy
                    try:
                        with torch.no_grad():
                            sc = model.full_sort_predict(probe).cpu().numpy()
                        # measure predicted score for true item
                        ti = int(true_items[i])
                        score_ti = sc[i, ti] if ti < sc.shape[1] else 0.0
                    except Exception:
                        score_ti = 0.0
                    # we want to minimize the true item's score; choose candidate with smallest score
                    if score_ti < best_drop:
                        best_drop = score_ti
                        best_candidate = int(cand)
                seq[i, -1] = int(best_candidate)
            new[sk] = seq
            return new
    return new


def recommend_greedy(base_scores, K=1):
    return np.argsort(-base_scores)[:K].tolist()


def recommend_epsilon(base_scores, K=1, epsilon=0.1, n_items=None):
    if n_items is None:
        n_items = base_scores.shape[-1]
    if np.random.rand() < epsilon:
        return [int(np.random.randint(0, n_items)) for _ in range(K)]
    else:
        return recommend_greedy(base_scores, K=K)


def extract_true_items_from_interaction(interaction):
    try:
        nd = interaction.cpu().numpy()
    except Exception:
        try:
            nd = dict(interaction)
        except Exception:
            return None

    possible_keys = [
        'target_item', 'target', 'labels', 'label', 'item_id', 'item', 'item_id:token', 'item_id_list'
    ]
    for key in possible_keys:
        if key in nd:
            try:
                val = nd[key]
                a = np.array(val)
                a = a.squeeze()
                return a.reshape(-1)
            except Exception:
                continue

    seq_keys = ['item_seq', 'hist_item', 'item_list', 'item_seq_token', 'item_id_list']
    for sk in seq_keys:
        if sk in nd:
            try:
                val = nd[sk]
                seq = np.array(val)
                if 'item_seq_len' in nd:
                    lens = np.array(nd['item_seq_len']).reshape(-1)
                    last = []
                    for i, L in enumerate(lens):
                        if L > 0:
                            last.append(int(seq[i, L - 1]))
                        else:
                            last.append(int(seq[i, -1]))
                    return np.array(last)
                else:
                    return seq[:, -1].reshape(-1)
            except Exception:
                continue

    for k, v in nd.items():
        try:
            arr = np.array(v)
            if arr.ndim == 1 and np.issubdtype(arr.dtype, np.integer):
                return arr.reshape(-1)
        except Exception:
            continue

    return None


def run_simulation(cfg_path, model_ckpt, policies=('greedy',), K=1, epsilon=0.1, T=8, alpha=1.0, max_steps=0, out_dir=None):
    cfg, model, dataset, train_data, valid_data, test_data = load_model_and_data(
        cfg_path, model_ckpt, data_root=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Data'), device='cpu'
    )
    try:
        device = cfg['device']
    except Exception:
        device = 'cpu'
    model = model.to(device)
    model.eval()

    n_items = dataset.item_num if hasattr(dataset, 'item_num') else 0

    item_probs, item_ranks, catalog_size = build_item_popularity_from_dataloader(train_data)

    if out_dir is None:
        ts = int(time.time())
        out_dir = os.path.join('results', 'experiments', f'run_{ts}')
    os.makedirs(out_dir, exist_ok=True)

    records = []
    summary = {p: {'reward': 0.0, 'regret': 0.0, 'count': 0, 'nov_sum': 0.0, 'rank_sum': 0.0} for p in policies}
    cum_traces = {p: [] for p in policies}
    cum_counts = {p: 0 for p in policies}

    users_processed = 0

    for batch_idx, batch in enumerate(tqdm(test_data, desc='Sim replay')):
        if max_steps and users_processed >= max_steps:
            break

        interaction = batch[0] if isinstance(batch, tuple) else batch
        try:
            interaction = interaction.to(device)
        except Exception:
            pass

        with torch.no_grad():
            try:
                base_scores_batch = model.full_sort_predict(interaction).cpu().numpy()
            except Exception:
                try:
                    mapping = interaction.cpu().numpy()
                    base_scores_batch = model.full_sort_predict(mapping).cpu().numpy()
                except Exception:
                    continue

        B = base_scores_batch.shape[0]

        true_items = extract_true_items_from_interaction(interaction)
        if true_items is None:
            continue

        topk_base = np.argsort(-base_scores_batch, axis=1)[:, :K]
        oracle_rewards = np.array([1.0 if int(true_items[i]) in topk_base[i] else 0.0 for i in range(B)])

        recs_by_policy = {}
        if 'greedy' in policies:
            recs_by_policy['greedy'] = topk_base.tolist()
        if 'epsilon' in policies:
            eps_recs = []
            for i in range(B):
                if np.random.rand() < epsilon:
                    eps_recs.append([int(np.random.randint(0, n_items)) for _ in range(K)])
                else:
                    eps_recs.append(topk_base[i].tolist())
            recs_by_policy['epsilon'] = eps_recs
        if 'ucb' in policies:
            enable_mc_dropout(model)
            samples = []
            with torch.no_grad():
                for _ in range(T):
                    sc = model.full_sort_predict(interaction).cpu().numpy()
                    samples.append(sc)
            arr = np.stack(samples, axis=0)
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            ucb_scores = mean + alpha * std
            topk_ucb = np.argsort(-ucb_scores, axis=1)[:, :K]
            recs_by_policy['ucb'] = topk_ucb.tolist()

        for i in range(B):
            if max_steps and users_processed >= max_steps:
                break
            true_i = int(true_items[i])
            oracle_reward = float(oracle_rewards[i])
            for p in policies:
                recs = recs_by_policy.get(p, topk_base.tolist())
                rec = recs[i]
                reward = 1.0 if true_i in rec else 0.0
                regret = oracle_reward - reward
                summary[p]['reward'] += reward
                summary[p]['regret'] += regret
                summary[p]['count'] += 1
                cum_counts[p] += reward
                cum_traces[p].append(cum_counts[p])

                nov = novelty_of_recs(rec, item_probs) if item_probs else 0.0
                rnk = avg_popularity_rank(rec, item_ranks) if item_ranks else 0.0
                # normalize popularity rank to [0,1] by dividing by catalog size (max rank)
                try:
                    rnk_norm = float(rnk) / max(1, int(catalog_size))
                except Exception:
                    rnk_norm = 0.0
                summary[p]['nov_sum'] += nov
                summary[p]['rank_sum'] += rnk
                # track normalized rank sum as well
                summary[p].setdefault('rank_norm_sum', 0.0)
                summary[p]['rank_norm_sum'] += rnk_norm

                records.append({
                    'run_batch': batch_idx,
                    'user_in_batch': i,
                    'policy': p,
                    'true_item': true_i,
                    'recs': rec,
                    'reward': reward,
                    'regret': regret,
                    'novelty': nov,
                    'avg_pop_rank': rnk,
                    'avg_pop_rank_norm': rnk_norm,
                })

            users_processed += 1

    df = pd.DataFrame(records)
    per_step_csv = os.path.join(out_dir, 'per_step_log.csv')
    df.to_csv(per_step_csv, index=False)

    rows = []
    for p, stats in summary.items():
        cnt = stats['count'] or 1
        rows.append({
            'policy': p,
            'steps': stats['count'],
            'cum_reward': stats['reward'],
            'cum_regret': stats['regret'],
            'avg_reward': stats['reward'] / cnt,
            'avg_regret': stats['regret'] / cnt,
            'avg_novelty': stats['nov_sum'] / cnt if cnt else 0.0,
            'avg_pop_rank': stats['rank_sum'] / cnt if cnt else 0.0,
        })
    df_sum = pd.DataFrame(rows)
    sum_csv = os.path.join(out_dir, 'summary.csv')
    df_sum.to_csv(sum_csv, index=False)

    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        for p in policies:
            y = np.array(cum_traces[p])
            x = np.arange(1, len(y) + 1)
            plt.plot(x, y, label=p)
        plt.xlabel('Processed users')
        plt.ylabel('Cumulative rewards')
        plt.legend()
        plt.title(f'Cumulative reward traces for {os.path.basename(model_ckpt)}')
        plt.tight_layout()
        plot_path = os.path.join(out_dir, 'cumulative_rewards.png')
        plt.savefig(plot_path, dpi=150)
        print('Saved cumulative reward plot to', plot_path)
    except Exception as e:
        print('Could not create plot:', e)

    print('Saved per-step log to', per_step_csv)
    print('Saved summary to', sum_csv)
    return out_dir, df_sum


def main():
    parser = argparse.ArgumentParser(description='Simulated online replay for exploration policies')
    parser.add_argument('--model-ckpt', type=str, required=True, help='Path to model checkpoint (RecBole)')
    parser.add_argument('--config', type=str, required=False, help='Path to RecBole config YAML corresponding to the checkpoint')
    parser.add_argument('--policies', type=str, default='greedy,epsilon,ucb', help='Comma-separated policies to run')
    parser.add_argument('--K', type=int, default=1, help='Top-K for recommendations')
    parser.add_argument('--epsilon', type=float, default=0.1, help='Epsilon for epsilon-greedy')
    parser.add_argument('--T', type=int, default=8, help='MC-dropout samples for UCB')
    parser.add_argument('--alpha', type=float, default=1.0, help='UCB alpha')
    parser.add_argument('--max-steps', type=int, default=0, help='Limit number of replay steps (0 = all)')
    parser.add_argument('--out-dir', type=str, default=None, help='Output directory for logs')
    args = parser.parse_args()

    policies = [p.strip() for p in args.policies.split(',') if p.strip()]
    if not args.config:
        parser.error('Please provide --config path to the RecBole config YAML for this model')
    out = run_simulation(args.config, args.model_ckpt, policies=policies, K=args.K, epsilon=args.epsilon, T=args.T, alpha=args.alpha, max_steps=args.max_steps, out_dir=args.out_dir)
    print('Experiment outputs saved to', out)


if __name__ == '__main__':
    main()
