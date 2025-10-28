#!/usr/bin/env python3
"""
Lightweight runner to load a trained RecBole model and run the inference routine.

This file is suitable to be packaged with PyInstaller. It accepts command-line
arguments that point to the model checkpoint and (optionally) a config file.
"""
import os
import sys
import argparse

# ensure project root is on sys.path so imports like `from src.inference import run_inference` work
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

def main():
    ap = argparse.ArgumentParser(description='Run inference using packaged model')
    ap.add_argument('--model-file', '-m', required=True, help='Path to the saved model file (checkpoint)')
    ap.add_argument('--K', type=int, default=5, help='Top-K for hit@K')
    ap.add_argument('--epsilon', type=float, default=0.1, help='Epsilon for epsilon-greedy')
    ap.add_argument('--T', type=int, default=10, help='Number of MC dropout samples')
    ap.add_argument('--alpha', type=float, default=1.0, help='UCB alpha parameter')
    ap.add_argument('--max-samples', type=int, default=0, help='Optional: limit number of test interactions (0 = no limit)')
    ap.add_argument('--config-file', '-c', default=None, help='Optional: path to RecBole config YAML (required for some checkpoints that only contain state_dict)')
    ap.add_argument('--quiet', action='store_true', help='Suppress verbose output')
    args = ap.parse_args()

    # Import locally (after sys.path update). If the project `src` package
    # isn't available in the frozen app, fall back to an inline implementation
    # that mirrors `src/inference.py` (this makes the executable self-contained).
    try:
        from src.inference import run_inference
    except Exception as e:
        print('Could not import src.inference, using local fallback. Import error:', e)

        # Local fallback implementations (copied from src/inference.py cleaned)
        import torch
        import numpy as np
        import random

        def load_data_and_model(model_file, config_file=None):
            # Lightweight fallback that avoids importing recbole.quick_start (ray)
            # Fix compatibility for NumPy 2.0 where np.float_ / np.int_ were removed
            # RecBole (and some older libs) still reference np.float_ / np.int_
            # so provide reasonable aliases if missing.
            if not hasattr(np, 'float_'):
                np.float_ = np.float64
            if not hasattr(np, 'int_'):
                np.int_ = np.int64
            if not hasattr(np, 'complex_'):
                np.complex_ = np.complex128
            if not hasattr(np, 'bool_'):
                np.bool_ = bool
            if not hasattr(np, 'object_'):
                np.object_ = object
            if not hasattr(np, 'unicode_'):
                np.unicode_ = np.str_

            from logging import getLogger
            from recbole.config import Config
            from recbole.data import create_dataset, data_preparation
            from recbole.utils import init_seed, init_logger, get_model
            checkpoint = torch.load(model_file, map_location=torch.device('cpu'))

            # Case A: checkpoint includes RecBole-style metadata including 'config'
            if isinstance(checkpoint, dict) and 'config' in checkpoint:
                config = checkpoint['config']

                init_seed(config["seed"], config.get("reproducibility", False))
                init_logger(config)
                logger = getLogger()
                logger.info(config)

                dataset = create_dataset(config)
                logger.info(dataset)
                train_data, valid_data, test_data = data_preparation(config, dataset)

                if isinstance(config.get("device"), str) and "cuda" in config.get("device", "").lower() and not torch.cuda.is_available():
                    config["device"] = "cpu"

                init_seed(config["seed"] + config.get("local_rank", 0), config.get("reproducibility", False))
                model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
                model.load_state_dict(checkpoint["state_dict"])
                model.load_other_parameter(checkpoint.get("other_parameter"))

                return config, model, dataset, train_data, valid_data, test_data

            # Case B: checkpoint is a plain state_dict (OrderedDict). Require a config YAML
            # so we can instantiate the model architecture and load the weights.
            else:
                if not config_file:
                    print("Checkpoint appears to be a state_dict only. Pass --config-file to provide a RecBole config YAML to instantiate the model.")
                    sys.exit(2)

                config = Config(config_file_list=[config_file])
                # Ensure device is CPU if CUDA not available
                if isinstance(config.get('device'), str) and 'cuda' in config.get('device', '').lower() and not torch.cuda.is_available():
                    config['device'] = 'cpu'

                init_seed(config["seed"], config.get("reproducibility", False))
                init_logger(config)
                logger = getLogger()
                logger.info(config)

                dataset = create_dataset(config)
                logger.info(dataset)
                train_data, valid_data, test_data = data_preparation(config, dataset)

                init_seed(config["seed"] + config.get("local_rank", 0), config.get("reproducibility", False))
                model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
                # checkpoint here is the state_dict
                model.load_state_dict(checkpoint)

                return config, model, dataset, train_data, valid_data, test_data

        def enable_mc_dropout(model):
            for m in model.modules():
                if isinstance(m, torch.nn.Dropout):
                    m.train()

        def mc_dropout_scores(model, interaction, T=10):
            enable_mc_dropout(model)
            scores = []
            with torch.no_grad():
                for _ in range(T):
                    sc = model.full_sort_predict(interaction)
                    scores.append(sc.cpu().numpy())
            arr = np.stack(scores, axis=0)
            mean = arr.mean(axis=0)[0]
            std = arr.std(axis=0)[0]
            return mean, std

        def ucb_score(mean, std, alpha=1.0):
            return mean + alpha * std

        def epsilon_pick(scores, epsilon):
            if random.random() < epsilon:
                return random.randint(0, len(scores) - 1)
            else:
                return int(np.argmax(scores))

        def run_inference(model_file, K=5, epsilon=0.1, T=10, alpha=1.0, config_file=None):
            config, model, dataset, train_data, valid_data, test_data = load_data_and_model(model_file=model_file, config_file=config_file)
            device = config['device']
            model = model.to(device)
            model.eval()

            hits = {'base': 0, 'ucb': 0, 'epsilon': 0}
            count = 0

            for interaction in test_data:
                interaction = {k: v.to(device) for k, v in interaction.items()}
                with torch.no_grad():
                    base_scores = model.full_sort_predict(interaction).cpu().numpy()[0]
                mean, std = mc_dropout_scores(model, interaction, T=T)
                ucb_scores = ucb_score(mean, std, alpha)
                true_item = interaction['target_item'].cpu().item()
                topk_base = np.argsort(-base_scores)[:K]
                topk_ucb = np.argsort(-ucb_scores)[:K]
                pick = epsilon_pick(base_scores, epsilon)
                if true_item in topk_base:
                    hits['base'] += 1
                if true_item in topk_ucb:
                    hits['ucb'] += 1
                if pick == true_item:
                    hits['epsilon'] += 1
                count += 1

                try:
                    import os
                    max_test = int(os.environ.get('RECSYS_MAX_TEST', '0'))
                except Exception:
                    max_test = 0
                if max_test > 0 and count >= max_test:
                    break

            print("Results (Hit@K):")
            print("Baseline:", hits['base'] / count)
            print("UCB:", hits['ucb'] / count)
            print("Epsilon:", hits['epsilon'] / count)

    if not os.path.exists(args.model_file):
        print(f"Model file not found: {args.model_file}")
        sys.exit(2)

    # Optional: limit number of test interactions for faster testing
    if args.max_samples and args.max_samples > 0:
        os.environ['RECSYS_MAX_TEST'] = str(args.max_samples)

    # Run the inference routine (this prints results to stdout)
    run_inference(model_file=args.model_file, K=args.K, epsilon=args.epsilon, T=args.T, alpha=args.alpha, config_file=args.config_file)

if __name__ == '__main__':
    main()
