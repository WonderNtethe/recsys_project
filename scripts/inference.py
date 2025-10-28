# scripts/inference.py

import argparse
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import init_seed, init_logger
from recbole_mod.model_wrappers import ModelWrapper

def inference(config_path, model_name, dataset_name='YooChoose'):
    # set seed, load config
    init_seed(2022, reproducibility=True)
    config = Config(config_file_list=[config_path])
    init_logger(config)

    dataset = create_dataset(config)
    train_loader, valid_loader, test_loader = data_preparation(config, dataset)

    # load model checkpoint (RecBole default saved best)
    from recbole.model import load_model
    model = load_model(config, dataset)

    wrapper = ModelWrapper(model, dataset, config)

    # For each interaction in test_loader, do prediction / exploration
    for interaction in test_loader:
        # You can get user, item history, etc from interaction
        # Use wrapper.mc_ucb_score / wrapper.epsilon_pick etc
        sc_ucb = wrapper.mc_ucb_score(interaction, T=5, alpha=1.0)
        sc_base = wrapper.full_score(interaction)
        # compare etc, store results

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=str, required=True)
    ap.add_argument('--model', type=str, required=True)
    args = ap.parse_args()
    inference(args.config, args.model)
