"""notebook_runner.py
A compact, standalone runner extracted from `rec_evaluation.ipynb`.
Accepts --model-file and --config-file and runs a tiny evaluation (few batches) to verify loading.
"""
import argparse
import os
import sys
import time
from collections import Counter
import math

import torch
import numpy as np

# NumPy compatibility shims (some older libs expect these names)
if not hasattr(np, 'float_'):
    np.float_ = np.float64
if not hasattr(np, 'complex_'):
    np.complex_ = np.complex128
if not hasattr(np, 'unicode_'):
    np.unicode_ = np.str_
if not hasattr(np, 'bytes_'):
    # fixed: assign to builtin bytes type instead of referencing missing attribute
    np.bytes_ = bytes
if not hasattr(np, 'object_'):
    np.object_ = object

try:
    # Some RecBole optional dependencies are not installed in the build environment
    # and are imported at package-import time inside recbole.model. To avoid
    # import errors in the frozen exe, inject lightweight dummy modules for
    # known optional packages that we don't actually need at inference time.
    import types, sys
    _optional_dummy = ['kmeans_pytorch', 'lightgbm', 'xgboost', 'implicit', 'faiss', 'ray']
    for _m in _optional_dummy:
        if _m not in sys.modules:
            mod = types.ModuleType(_m)
            # provide minimal exported names for known optional libs so
            # `from <lib> import name` statements won't fail during import
            if _m == 'kmeans_pytorch':
                # ldiffrec does `from kmeans_pytorch import kmeans`
                mod.kmeans = lambda *a, **kw: None
            sys.modules[_m] = mod

    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import init_seed, init_logger
    # SASRec used in the notebook; fall back to generic sequential model if import path differs
    try:
        from recbole.model.sequential_recommender import SASRec
    except Exception:
        # fallback: try to import from recbole.model import sasrec
        from recbole.model import sasrec as SASRecModule
        SASRec = getattr(SASRecModule, 'SASRec')
except Exception as e:
    # Fail with a concise, actionable message instead of raising a deep traceback immediately.
    print("Required RecBole imports failed:", e)
    print("Make sure recbole and its dependencies (torch, pandas, numpy) are installed in the Python environment.")
    print("Example: pip install recbole torch pandas numpy")
    sys.exit(1)


def load_model_and_data(model_file, config_file=None, base_dir=None, device='cpu'):
    """Load dataset and model. Supports checkpoints that are either plain state_dicts or RecBole checkpoint dicts.
    Returns: config, dataset, test_data_loader, model
    """
    base_dir = base_dir or os.getcwd()
    # Prepare config
    if config_file is None:
        # default relative config (as in the repo)
        config_file = os.path.join(base_dir, 'configs', 'yoochoose_full_manual.yaml')

    # If relative paths were provided, resolve against base_dir
    if not os.path.isabs(model_file):
        model_file = os.path.join(base_dir, model_file)
    if not os.path.isabs(config_file):
        config_file = os.path.join(base_dir, config_file)

    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Config file not found: {config_file}")

    print(f"Loading Config from {config_file} (device={device})")
    # RecBole Config may not accept a `device` kw in all versions; construct without it
    cfg = Config(config_file_list=[config_file])
    # Ensure data_path points to local data dir if user provided base_dir (safer check)
    local_data_dir = os.path.join(base_dir, 'Data')
    if os.path.isdir(local_data_dir):
        cfg['data_path'] = local_data_dir
    else:
        cfg['data_path'] = cfg.get('data_path', cfg.get('data_path', '.'))
    cfg['device'] = device

    # Seed & logger
    init_seed(2022, reproducibility=True)
    try:
        init_logger(cfg)
    except Exception:
        # logger optional
        pass

    # Create dataset and data loaders
    print('Creating dataset...')
    try:
        dataset = create_dataset(cfg)
        _, _, test_data = data_preparation(cfg, dataset)
    except Exception as e:
        print("Failed to create dataset / data loaders:", e)
        print("Ensure the configured data path contains the expected files. cfg['data_path']=", cfg.get('data_path'))
        raise

    print('Dataset created. #items=', getattr(dataset, 'item_num', None))

    # Instantiate model class
    print('Instantiating model class...')
    try:
        model = SASRec(cfg, dataset)
    except Exception as e:
        print("Failed to instantiate model class:", e)
        print("Check that the config matches the model and RecBole version.")
        raise

    # Load checkpoint
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model file not found: {model_file}")

    print(f"Loading checkpoint from {model_file} (map to {device})")
    checkpoint = torch.load(model_file, map_location=torch.device(device))

    # Accept either RecBole-style dict with 'model' / 'state_dict' or plain state_dict
    state_dict = None
    if isinstance(checkpoint, dict) and ('state_dict' in checkpoint or 'model_state_dict' in checkpoint or 'model' in checkpoint):
        # Try common keys
        for key in ('state_dict', 'model_state_dict', 'model'):
            if key in checkpoint:
                state_dict = checkpoint[key]
                break
    elif isinstance(checkpoint, dict) and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        # plain state_dict saved as dict of tensors
        state_dict = checkpoint
    else:
        # Could be other RecBole saved format; attempt to load into model directly
        try:
            model.load_state_dict(checkpoint)
            state_dict = None
        except Exception:
            raise RuntimeError('Unrecognized checkpoint format; please provide config-file for state_dict-only checkpoints or a RecBole checkpoint containing model weights.')

    if state_dict is not None:
        # Some state dicts may be wrapped under 'state_dict' or contain extra prefixes
        try:
            model.load_state_dict(state_dict)
        except RuntimeError as e:
            # try stripping 'module.' prefixes (e.g., DataParallel)
            new_state = {}
            for k, v in state_dict.items():
                nk = k.replace('module.', '')
                new_state[nk] = v
            model.load_state_dict(new_state)

    model.to(device)
    model.eval()

    return cfg, dataset, test_data, model


def evaluate_sample_batch(model, batch, k=10, device='cpu'):
    """Given a RecBole batch (Interaction), compute top-k and whether the positive item is in it."""
    if isinstance(batch, tuple):
        batch = batch[0]
    # Some Interaction-like objects may not implement .to; guard it.
    if hasattr(batch, 'to'):
        batch = batch.to(device)
    with torch.no_grad():
        scores = model.full_sort_predict(batch)  # [B, n_items]
    topk = torch.topk(scores, k=k, dim=1).indices  # [B,k]

    # Try to extract pos item
    pos = None
    for cand in ['item_id', 'target_item', 'item_id_list', 'item_id:token']:
        if cand in batch.columns:
            pos = batch[cand]
            # if sequence, take last
            if pos.ndim > 1:
                pos = pos[:, -1]
            break
    if pos is None:
        # best-effort: pick second column
        try:
            pos = batch[ list(batch.columns)[1] ]
            if pos.ndim > 1:
                pos = pos[:, -1]
        except Exception:
            pos = None

    hits = []
    if pos is not None:
        pos = pos.detach().cpu().tolist()
        for i in range(len(pos)):
            hits.append(1.0 if int(pos[i]) in topk[i].cpu().tolist() else 0.0)
    else:
        hits = [0.0 for _ in range(topk.shape[0])]

    return topk, hits


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--model-file', default=os.path.join('saved_models', 'sasrec_yoochoose_full.pt'))
    p.add_argument('--config-file', default=os.path.join('configs', 'yoochoose_full_manual.yaml'))
    p.add_argument('--max-samples', type=int, default=5, help='Number of test batches to run for quick smoke test')
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--device', default=None, help="Device to run on, e.g. 'cpu' or 'cuda'. If not set, autodetects CUDA.")
    p.add_argument('--base-dir', default=None, help="Repository base dir to resolve relative paths (defaults to cwd).")
    args = p.parse_args(argv)

    # device selection: prefer explicit arg, otherwise autodetect CUDA
    if args.device:
        device = args.device
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Target device:', device)
    # base_dir: where the exe/script runs; attempt to locate repo root (one level up if running from dist)
    base_dir = os.path.abspath(args.base_dir) if args.base_dir else os.path.abspath(os.getcwd())

    try:
        cfg, dataset, test_data, model = load_model_and_data(args.model_file, config_file=args.config_file, base_dir=base_dir, device=device)
    except Exception as e:
        print('Failed to load model/data:', e)
        print("Hint: verify that the files exist under base dir:", base_dir)
        sys.exit(1)

    # Run small evaluation over a few batches
    max_samples = max(1, args.max_samples)
    total = 0
    hits_sum = 0.0
    for i, batch in enumerate(test_data):
        if i >= max_samples:
            break
        try:
            topk, hits = evaluate_sample_batch(model, batch, k=args.k, device=device)
            print(f'Batch {i}: hits per instance:', hits)
            hits_sum += sum(hits)
            total += len(hits)
        except Exception as e:
            print('Error evaluating batch', i, e)

    if total > 0:
        hr = float(hits_sum) / total
        print(f'Aggregated HitRate@{args.k} over {total} instances: {hr:.4f}')
    else:
        print('No test instances evaluated.')


if __name__ == '__main__':
    main()
