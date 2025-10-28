"""
Local runner adapted from the notebook `rec_evaluation.ipynb`.
Place this file in `scripts/` and run from the repository root (PowerShell):

    python .\scripts\run_rec_evaluation_local.py

It will attempt to load RecBole, the dataset (from `Data/`), and saved model in `saved_models/`.
If recbole or other packages are missing, the script prints the pip command to install them.

NOTE: This is a pragmatic adapter. Depending on your environment and RecBole version, you may still need to adjust config YAML paths.
"""

import os
import sys
import time
from collections import Counter
import math

try:
    import torch
    import numpy as np
    import pandas as pd
    from tqdm import tqdm
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import init_seed, init_logger, get_model
    import argparse
except Exception as e:
    print("Missing dependency or import error:", e)
    print("Install dependencies with:")
    print(f"    {sys.executable} -m pip install recbole torch pandas numpy scikit-learn tqdm")
    sys.exit(1)


# NumPy alias fixes for older libraries (RecBole compatibility)
if not hasattr(np, 'float_'):
    np.float_ = np.float64
if not hasattr(np, 'complex_'):
    np.complex_ = np.complex128
if not hasattr(np, 'unicode_'):
    np.unicode_ = np.str_
if not hasattr(np, 'bytes_'):
    np.bytes_ = np.bytes_
if not hasattr(np, 'object_'):
    np.object_ = object

# --- Base paths ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
print('Base dir:', BASE_DIR)

MODEL_DIR_FULL = os.path.join(BASE_DIR, 'saved_models')
DATA_ROOT = os.path.join(BASE_DIR, 'Data')

# Models to evaluate: model display name, config filename under ./configs, and checkpoint filename under ./saved_models
MODELS_TO_EVAL = [
    {'display': 'SASRec', 'config': 'yoochoose_full_manual.yaml', 'ckpt': 'sasrec_yoochoose_full.pt'},
    {'display': 'GRU4Rec', 'config': 'gru4rec_yoochoose_manual.yaml', 'ckpt': 'gru4rec_yoochoose_full.pt'},
    {'display': 'Caser', 'config': 'caser_yoochoose_manual.yaml', 'ckpt': 'caser_yoochoose_full.pt'},
]

# --- Basic checks ---
print('Configs available in ./configs:')
for f in os.listdir(os.path.join(BASE_DIR, 'configs')):
    print('  ', f)
print('Saved models available in ./saved_models:')
for f in os.listdir(MODEL_DIR_FULL):
    print('  ', f)

# --- Device and reproducibility ---
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEVICE == 'cuda':
    print('CUDA available. Using GPU.')
else:
    print('CUDA not available. Using CPU.')
    DEVICE = 'cpu'

init_seed(2022, reproducibility=True)

# --- CLI args ---
parser = argparse.ArgumentParser(description='Run local RecBole model evaluations (SASRec, GRU4Rec, Caser)')
parser.add_argument('--models', type=str, default='all', help="Comma-separated model display names to run (e.g. 'SASRec,GRU4Rec') or 'all'")
parser.add_argument('--k', type=int, default=None, help='Override top-k for evaluation (default uses config topk or 10)')
parser.add_argument('--device', type=str, default=None, help="Override device: 'cpu' or 'cuda'")
parser.add_argument('--limit-test-batches', type=int, default=0, help='If >0, limit number of test DataLoader batches processed (fast smoke test)')
parser.add_argument('--no-plot', action='store_true', help='Do not save PNG plots (only CSV)')
parser.add_argument('--eval-mode', type=str, default='full', choices=['full', 'sampled'], help="Evaluation mode: 'full' (full-sort) or 'sampled' (negative sampling)")
parser.add_argument('--num-neg', type=int, default=100, help='Number of negative samples per test instance when using sampled eval')
parser.add_argument('--seed', type=int, default=2022, help='Random seed for negative sampling')
args = parser.parse_args()

# Apply device override if provided
if args.device:
    if args.device.lower() in ('cpu', 'cuda'):
        DEVICE = args.device.lower()
    else:
        print(f"Unknown device override '{args.device}', ignoring.")

# Filter models to run
if args.models and args.models.lower() != 'all':
    wanted = [x.strip().lower() for x in args.models.split(',') if x.strip()]
    MODELS_TO_EVAL = [m for m in MODELS_TO_EVAL if m['display'].lower() in wanted]
    if not MODELS_TO_EVAL:
        print('No matching models found for --models filter; exiting.')
        sys.exit(1)

# Seed global RNGs from CLI seed for reproducible negative sampling
np.random.seed(args.seed)
torch.manual_seed(args.seed)

def safe_load_config_and_dataset(config_filename):
    """Load a RecBole Config and dataset/data loaders given a config filename (relative to ./configs).

    Returns (cfg, dataset, train_data, valid_data, test_data)
    Raises RuntimeError on failure with helpful message.
    """
    cfg_path = os.path.join(BASE_DIR, 'configs', config_filename)
    if not os.path.exists(cfg_path):
        raise RuntimeError(f'Config file {cfg_path} not found')

    cfg = Config(config_file_list=[cfg_path])
    # Point data_path to local Data/ by default (config may contain absolute paths from Colab)
    cfg['data_path'] = DATA_ROOT
    # safe dataset name
    try:
        dataset_name = cfg['dataset']
    except Exception:
        dataset_name = 'YooChoose'
    cfg['dataset'] = dataset_name
    # Set device explicitly if possible
    try:
        cfg['device'] = DEVICE
    except Exception:
        pass
    init_logger(cfg)

    # Detect whether the dataset files are under Data/<dataset>/ or Data/<dataset>.inter
    candidate1 = os.path.join(DATA_ROOT, f"{dataset_name}.inter")
    candidate2 = os.path.join(DATA_ROOT, dataset_name, f"{dataset_name}.inter")
    if os.path.exists(candidate2):
        cfg['data_path'] = os.path.join(DATA_ROOT, dataset_name)
    elif os.path.exists(candidate1):
        cfg['data_path'] = DATA_ROOT
    else:
        raise RuntimeError(f"Could not find {candidate1} or {candidate2}; ensure dataset files are under Data/ or Data/{dataset_name}/")

    dataset = create_dataset(cfg)
    train_data, valid_data, test_data = data_preparation(cfg, dataset)
    return cfg, dataset, train_data, valid_data, test_data

# --- Utilities (simplified from notebook) ---
@torch.no_grad()
def full_sort_scores_for_loader(model, cfg, data_loader, dataset_obj, max_batches=0):
    """Compute full-sort scores and ground-truth positions for a RecBole DataLoader.

    Returns (scores_tensor, pos_tensor).
    """
    device = DEVICE
    all_scores = []
    all_pos = []
    for i, batch in enumerate(tqdm(data_loader, desc='Scoring')):
        if isinstance(batch, tuple):
            batch = batch[0]
        batch = batch.to(device)
        scores = model.full_sort_predict(batch)  # [B, n_items]
        all_scores.append(scores.detach().cpu())
        # heuristics for pos item
        pos = None
        for candidate in ['item_id', 'item_id:token', 'item_id_list', getattr(dataset_obj, 'ITEM_ID_FIELD', None)]:
            if candidate and candidate in batch.columns:
                pos = batch[candidate].detach().cpu()
                if candidate == 'item_id_list' and pos.ndim > 1:
                    pos = pos[:, -1]
                break
        if pos is None:
            # fallback - try second column
            cols = list(batch.columns)
            if len(cols) > 1:
                pos = batch[cols[1]].detach().cpu()
        all_pos.append(pos.long())
        # respect max_batches limit (0 means unlimited)
        if max_batches and (i + 1) >= max_batches:
            break
    scores_tensor = torch.cat(all_scores, dim=0)
    pos_tensor = torch.cat(all_pos, dim=0)
    return scores_tensor, pos_tensor


def greedy_topk(scores, k=10):
    return torch.topk(scores, k=k, dim=1).indices


def hr_ndcg_at_k(topk_idx, pos_items):
    hits = []
    ndcgs = []
    N = topk_idx.shape[0]
    for i in range(N):
        recs = topk_idx[i].tolist()
        gt = int(pos_items[i])
        if gt in recs:
            hits.append(1.0)
            rank = recs.index(gt)
            ndcgs.append(1.0 / math.log2(rank + 2))
        else:
            hits.append(0.0)
            ndcgs.append(0.0)
    return float(sum(hits) / max(1, len(hits))), float(sum(ndcgs) / max(1, len(ndcgs)))


def catalog_coverage(topk_idx, n_items):
    unique = torch.unique(topk_idx).numel()
    return 100.0 * unique / max(1, n_items)


def build_user_interactions(dataset_obj):
    """Build a dict mapping user -> set(item) from dataset.inter_feat (pandas DataFrame)."""
    try:
        df = dataset_obj.inter_feat
        uid_field = getattr(dataset_obj, 'USER_ID_FIELD', 'user_id')
        iid_field = getattr(dataset_obj, 'ITEM_ID_FIELD', 'item_id')
        user_map = {}
        for _, row in df.iterrows():
            u = int(row[uid_field])
            i = int(row[iid_field])
            user_map.setdefault(u, set()).add(i)
        return user_map
    except Exception:
        # fallback: empty sets
        return {}


def sampled_scores_for_loader(model, cfg, data_loader, dataset_obj, num_neg=100, k=10, max_batches=0):
    """Perform negative-sampled evaluation. Returns (hr, ndcg, coverage).

    For each test interaction, sample `num_neg` negatives (excluding items the user has interacted with),
    score positives + negatives with model.predict (fallback to full_sort if predict missing),
    and compute HR/NDCG at k over the candidate set.
    """
    device = DEVICE
    uid_field = getattr(dataset_obj, 'USER_ID_FIELD', 'user_id')
    iid_field = getattr(dataset_obj, 'ITEM_ID_FIELD', 'item_id')
    user_inter = build_user_interactions(dataset_obj)
    hits = []
    ndcgs = []
    recommended_items = []
    n_items = dataset_obj.item_num

    for b_idx, batch in enumerate(tqdm(data_loader, desc='Scoring (sampled)')):
        if isinstance(batch, tuple):
            batch = batch[0]

        # compute full-sort scores for this batch (so we can index candidates). This keeps scoring
        # consistent with full_sort behavior and avoids calling model.forward per candidate.
        try:
            batch_device = batch.to(device)
            all_item_scores = model.full_sort_predict(batch_device).detach().cpu().numpy()  # shape [B, n_items]
        except Exception:
            all_item_scores = None

        # try to extract user and pos arrays similarly to full_sort helper
        pos = None
        users = None
        for candidate in [iid_field, 'item_id', 'item_id:token', 'item_id_list']:
            if candidate and candidate in batch.columns:
                pos = batch[candidate]
                break
        for candidate in [uid_field, 'user_id']:
            if candidate and candidate in batch.columns:
                users = batch[candidate]
                break

        if pos is None or users is None:
            # skip if we can't extract
            continue

        batch_size = pos.shape[0]
        for i in range(batch_size):
            u = int(users[i])
            true_i = int(pos[i])

            # sample negatives
            negs = []
            user_seen = user_inter.get(u, set())
            # avoid the true item
            while len(negs) < num_neg:
                candidate = int(np.random.randint(0, n_items))
                if candidate == true_i or (user_seen and candidate in user_seen):
                    continue
                negs.append(candidate)

            candidates = negs + [true_i]

            # get candidate scores by indexing full-sort predictions when available
            if all_item_scores is not None:
                try:
                    arr = all_item_scores[i, candidates]
                except Exception:
                    # indexing failed for some reason; fall back to per-candidate
                    arr = None
            else:
                arr = None

            if arr is None:
                # fallback: compute per-candidate using model.predict/forward with sequence context
                scores = []
                seq_col = 'item_id_list' if 'item_id_list' in batch.columns else None
                seq_len_col = 'item_length' if 'item_length' in batch.columns else None
                for cand in candidates:
                    try:
                        inter = {uid_field: torch.tensor([u], dtype=torch.long).to(device),
                                 iid_field: torch.tensor([cand], dtype=torch.long).to(device)}
                        if seq_col is not None:
                            inter['item_seq'] = batch[seq_col][i].unsqueeze(0).to(device)
                        if seq_len_col is not None:
                            inter['item_seq_len'] = torch.tensor([int(batch[seq_len_col][i])], dtype=torch.long).to(device)
                        try:
                            sc = model.predict(inter)
                        except Exception:
                            sc = model.forward(**inter)
                        if isinstance(sc, torch.Tensor):
                            sc_val = float(sc.detach().cpu().numpy().squeeze())
                        else:
                            sc_val = float(sc)
                    except Exception:
                        sc_val = -1e9
                    scores.append(sc_val)
                arr = np.array(scores)

            order = np.argsort(-arr)
            rank = int(np.where(order == (len(candidates) - 1))[0][0])
            if rank < k:
                hits.append(1.0)
                ndcgs.append(1.0 / math.log2(rank + 2))
            else:
                hits.append(0.0)
                ndcgs.append(0.0)

            # record recommended topk items (from candidates)
            topk_idx = order[:k]
            recs = [candidates[idx] for idx in topk_idx]
            recommended_items.extend(recs)

        if max_batches and (b_idx + 1) >= max_batches:
            break

    hr = float(np.mean(hits)) if hits else 0.0
    ndcg = float(np.mean(ndcgs)) if ndcgs else 0.0
    unique_rec = len(set(recommended_items))
    cov = 100.0 * unique_rec / max(1, n_items)
    return hr, ndcg, cov

# --- Evaluate greedy strategy and print ---
print('\nRunning greedy full-sort evaluation for each model (may be slow)...')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
all_results = []

for m in MODELS_TO_EVAL:
    print('\n--- Evaluating model:', m['display'], '---')
    try:
        cfg, dataset, train_data, valid_data, test_data = safe_load_config_and_dataset(m['config'])
        print(f"Dataset loaded: users={dataset.user_num} items={dataset.item_num} interactions={len(dataset.inter_feat)}")
        print('Splits sizes: train=%d valid=%d test=%d' % (len(train_data), len(valid_data), len(test_data)))
    except Exception as e:
        print(f"Skipping {m['display']}: failed to load config/dataset: {e}")
        continue

    ckpt_path = os.path.join(MODEL_DIR_FULL, m['ckpt'])
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint {ckpt_path} not found for {m['display']}; skipping.")
        continue

    # Instantiate model via RecBole's get_model factory
    try:
        model_cls = get_model(cfg['model'])
        model = model_cls(cfg, dataset).to(DEVICE)
    except Exception as e:
        print(f"Failed to instantiate model class for {m['display']}: {e}")
        continue

    # Robust checkpoint loading: saved files may be state_dict or dict with keys
    try:
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        if isinstance(ckpt, dict):
            # common keys: 'state_dict', 'model_state_dict', or direct state dict
            if 'state_dict' in ckpt:
                sd = ckpt['state_dict']
            elif 'model_state_dict' in ckpt:
                sd = ckpt['model_state_dict']
            else:
                # it might be already a state dict (mapping of tensors) stored inside a dict
                sd = ckpt
        else:
            sd = ckpt
    except Exception as e:
        print(f"Error loading checkpoint {ckpt_path}: {e}")
        continue

    try:
        model.load_state_dict(sd)
        model.eval()
        print('Model loaded successfully from', ckpt_path)
    except Exception as e:
        print(f'Error loading state dict into model for {m["display"]}: {e}')
        continue

    # If sampled-mode, print a debug example for the first test batch to validate id mappings and scores
    if args.eval_mode == 'sampled':
        try:
            it = iter(test_data)
            batch = next(it)
            if isinstance(batch, tuple):
                batch = batch[0]
            print('\n=== Debug: sample test batch columns ===')
            try:
                print('batch.columns:', list(batch.columns))
            except Exception:
                print('batch has no .columns attribute, repr: ', repr(batch))

            # try to extract user and pos similarly to sampled_scores_for_loader
            uid_field = getattr(dataset, 'USER_ID_FIELD', 'user_id')
            iid_field = getattr(dataset, 'ITEM_ID_FIELD', 'item_id')
            pos = None
            users = None
            for candidate in [iid_field, 'item_id', 'item_id:token', 'item_id_list']:
                if candidate and candidate in batch.columns:
                    pos = batch[candidate]
                    break
            for candidate in [uid_field, 'user_id']:
                if candidate and candidate in batch.columns:
                    users = batch[candidate]
                    break

            if pos is not None and users is not None:
                u = int(users[0])
                true_i = int(pos[0])
                n_items = dataset.item_num
                num_debug = min(20, max(5, args.num_neg))
                negs = []
                user_map = build_user_interactions(dataset)
                user_seen = user_map.get(u, set())
                while len(negs) < num_debug:
                    candidate = int(np.random.randint(0, n_items))
                    if candidate == true_i or (user_seen and candidate in user_seen):
                        continue
                    negs.append(candidate)

                candidates = negs + [true_i]
                print(f'DEBUG user={u} true_item={true_i} n_items={n_items} sample_negatives={len(negs)}')
                print('candidates (sample):', candidates)

                # Score candidates and print
                scores = []
                # include sequence context if available in the debug batch
                seq_col = 'item_id_list' if 'item_id_list' in batch.columns else None
                seq_len_col = 'item_length' if 'item_length' in batch.columns else None
                for cand in candidates:
                    try:
                        inter = {uid_field: torch.tensor([u], dtype=torch.long).to(DEVICE),
                                 iid_field: torch.tensor([cand], dtype=torch.long).to(DEVICE)}
                        if seq_col is not None:
                            inter['item_seq'] = batch[seq_col][0].unsqueeze(0).to(DEVICE)
                        if seq_len_col is not None:
                            inter['item_seq_len'] = torch.tensor([int(batch[seq_len_col][0])], dtype=torch.long).to(DEVICE)
                        try:
                            sc = model.predict(inter)
                        except Exception:
                            sc = model.forward(**inter)
                        if isinstance(sc, torch.Tensor):
                            sc_val = float(sc.detach().cpu().numpy().squeeze())
                        else:
                            sc_val = float(sc)
                    except Exception as e:
                        sc_val = None
                        print('Scoring error for candidate', cand, ':', e)
                    scores.append(sc_val)
                print('scores:', scores)
            else:
                print('Could not extract users/pos from batch for debug; columns:', list(getattr(batch, 'columns', [])))
        except StopIteration:
            print('Test data iterator is empty; cannot debug sample batch')
        except Exception as e:
            print('Debug sampling failed with exception:', e)

    # Branch evaluation mode: full (full-sort) or sampled (negative sampling)
    try:
        # k precedence: CLI override -> config 'topk' -> default 10
        try:
            if args.k is not None:
                k = args.k
            else:
                k = cfg['topk'][0] if cfg.get('topk', None) else 10
        except Exception:
            k = 10

        start = time.time()
        if args.eval_mode == 'sampled':
            hr, ndcg, cov = sampled_scores_for_loader(model, cfg, test_data, dataset, num_neg=args.num_neg, k=k, max_batches=args.limit_test_batches)
            strategy = f'sampled_{args.num_neg}'
        else:
            scores, pos = full_sort_scores_for_loader(model, cfg, test_data, dataset, max_batches=args.limit_test_batches)
            topk = greedy_topk(scores, k=k)
            hr, ndcg = hr_ndcg_at_k(topk, pos)
            cov = catalog_coverage(topk, dataset.item_num)
            strategy = 'greedy'

        elapsed = time.time() - start
        print(f"Results for {m['display']}: HR@{k}={hr:.4f} NDCG@{k}={ndcg:.4f} Coverage%={cov:.2f} time_sec={elapsed:.1f}")

        timestamp = int(time.time())
        results = {
            'model': m['display'],
            'Strategy': strategy,
            'HR@k': hr,
            'NDCG@k': ndcg,
            'Coverage%': cov,
            'time_sec': round(elapsed, 2),
            'k': k,
            'ckpt': os.path.basename(ckpt_path),
        }
        all_results.append(results)

        # Save per-model CSV and PNG
        try:
            df = pd.DataFrame([results])
            csv_path = os.path.join(RESULTS_DIR, f"eval_results_{m['display'].lower()}_{timestamp}.csv")
            df.to_csv(csv_path, index=False)
            print('Saved results CSV:', csv_path)

            if not args.no_plot:
                import matplotlib.pyplot as plt
                plt.figure(figsize=(6,4))
                x = ['HR@k', 'Coverage%']
                y = [hr * 100 if hr <= 1 else hr, cov]
                plt.bar(x, y, color=['#2b8cbe', '#f03b20'])
                plt.ylim(0, max(100, max(y) * 1.1))
                plt.title(f"{m['display']}: HR vs Coverage (k={k})")
                plt.ylabel('Value')
                png_path = os.path.join(RESULTS_DIR, f"accuracy_vs_coverage_{m['display'].lower()}_{timestamp}.png")
                plt.tight_layout()
                plt.savefig(png_path, dpi=200)
                print('Saved plot PNG:', png_path)
        except Exception as e:
            print('Could not save per-model results or plot:', e)

    except Exception as e:
        print(f'Evaluation failed for {m["display"]}:', e)
        continue

# Save combined results
if all_results:
    try:
        df_all = pd.DataFrame(all_results)
        combined_csv = os.path.join(RESULTS_DIR, f'eval_results_all_{int(time.time())}.csv')
        df_all.to_csv(combined_csv, index=False)
        print('\nSaved combined results CSV:', combined_csv)
    except Exception as e:
        print('Failed to save combined results CSV:', e)

print('\nDone. Per-model CSV/PNG saved under results/.')
