import torch
import numpy as np
import random
# `load_data_and_model` was historically exposed from different places in
# different RecBole versions. Try the common locations for compatibility.
try:
    from recbole.utils import load_data_and_model
except Exception:
    # recbole.quick_start imports optional heavy deps (ray). Instead of
    # importing that module (which may fail if ray is not installed), provide
    # a lightweight local implementation of load_data_and_model that uses
    # the core recbole APIs. This mirrors recbole.quick_start.load_data_and_model.
    def load_data_and_model(model_file):
        """Load dataset, dataloaders and a saved model from a checkpoint file.

        This implementation avoids importing `ray` and uses only core recbole
        functions that should be available when RecBole is installed.
        """
        import torch
        from logging import getLogger
        from recbole.config import Config
        from recbole.data import create_dataset, data_preparation
        # import helpers from recbole.utils (these are available in typical installs)
        from recbole.utils import init_seed, init_logger, get_model

    # Load checkpoint mapping storages to CPU to avoid CUDA-device deserialization
    # errors when running on machines without CUDA. This is safe because we will
    # move the model to the configured device after loading; the config's device
    # will be adjusted below if CUDA is not available.
    checkpoint = torch.load(model_file, map_location=torch.device('cpu'))
        config = checkpoint["config"]
    init_seed(config["seed"], config.get("reproducibility", False))
        init_logger(config)
        logger = getLogger()
        logger.info(config)

        dataset = create_dataset(config)
        logger.info(dataset)
        train_data, valid_data, test_data = data_preparation(config, dataset)

        # If the checkpoint was saved on a CUDA device but this machine doesn't
        # have CUDA available, force the config device to CPU so model.to(...) is
        # safe and consistent with how we loaded the tensors above.
        if isinstance(config.get("device"), str) and "cuda" in config.get("device", "").lower() and not torch.cuda.is_available():
            config["device"] = "cpu"

        init_seed(config["seed"] + config.get("local_rank", 0), config.get("reproducibility", False))
        model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
        import torch
        import numpy as np
        import random

        # `load_data_and_model` was historically exposed from different places in
        # different RecBole versions. Try the common locations for compatibility.
        try:
            from recbole.utils import load_data_and_model
        except Exception:
            # recbole.quick_start imports optional heavy deps (ray). Instead of
            # importing that module (which may fail if ray is not installed), provide
            # a lightweight local implementation of load_data_and_model that uses
            # the core recbole APIs. This mirrors recbole.quick_start.load_data_and_model.
            def load_data_and_model(model_file):
                """Load dataset, dataloaders and a saved model from a checkpoint file.

                This implementation avoids importing `ray` and uses only core recbole
                functions that should be available when RecBole is installed.
                """
                import torch
                from logging import getLogger
                from recbole.config import Config
                from recbole.data import create_dataset, data_preparation
                # import helpers from recbole.utils (these are available in typical installs)
                from recbole.utils import init_seed, init_logger, get_model

                # Load checkpoint mapping storages to CPU to avoid CUDA-device deserialization
                # errors when running on machines without CUDA. This is safe because we will
                # move the model to the configured device after loading; the config's device
                # will be adjusted below if CUDA is not available.
                checkpoint = torch.load(model_file, map_location=torch.device('cpu'))
                config = checkpoint["config"]

                init_seed(config["seed"], config.get("reproducibility", False))
                init_logger(config)
                logger = getLogger()
                logger.info(config)

                dataset = create_dataset(config)
                logger.info(dataset)
                train_data, valid_data, test_data = data_preparation(config, dataset)

                # If the checkpoint was saved on a CUDA device but this machine doesn't
                # have CUDA available, force the config device to CPU so model.to(...) is
                # safe and consistent with how we loaded the tensors above.
                if isinstance(config.get("device"), str) and "cuda" in config.get("device", "").lower() and not torch.cuda.is_available():
                    config["device"] = "cpu"

                init_seed(config["seed"] + config.get("local_rank", 0), config.get("reproducibility", False))
                model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
                import torch
                import numpy as np
                import random

                # `load_data_and_model` was historically exposed from different places in
                # different RecBole versions. Try the common locations for compatibility.
                try:
                    from recbole.utils import load_data_and_model
                except Exception:
                    # recbole.quick_start imports optional heavy deps (ray). Instead of
                    # importing that module (which may fail if ray is not installed), provide
                    # a lightweight local implementation of load_data_and_model that uses
                    # the core recbole APIs. This mirrors recbole.quick_start.load_data_and_model.
                    def load_data_and_model(model_file):
                        """Load dataset, dataloaders and a saved model from a checkpoint file.

                        This implementation avoids importing `ray` and uses only core recbole
                        functions that should be available when RecBole is installed.
                        """
                        import torch
                        from logging import getLogger
                        from recbole.config import Config
                        from recbole.data import create_dataset, data_preparation
                        # import helpers from recbole.utils (these are available in typical installs)
                        from recbole.utils import init_seed, init_logger, get_model

                        # Load checkpoint mapping storages to CPU to avoid CUDA-device deserialization
                        # errors when running on machines without CUDA. This is safe because we will
                        # move the model to the configured device after loading; the config's device
                        # will be adjusted below if CUDA is not available.
                        checkpoint = torch.load(model_file, map_location=torch.device('cpu'))
                        config = checkpoint["config"]

                        init_seed(config["seed"], config.get("reproducibility", False))
                        init_logger(config)
                        logger = getLogger()
                        logger.info(config)

                        dataset = create_dataset(config)
                        logger.info(dataset)
                        train_data, valid_data, test_data = data_preparation(config, dataset)

                        # If the checkpoint was saved on a CUDA device but this machine doesn't
                        # have CUDA available, force the config device to CPU so model.to(...) is
                        # safe and consistent with how we loaded the tensors above.
                        if isinstance(config.get("device"), str) and "cuda" in config.get("device", "").lower() and not torch.cuda.is_available():
                            config["device"] = "cpu"

                        init_seed(config["seed"] + config.get("local_rank", 0), config.get("reproducibility", False))
                        model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
                        model.load_state_dict(checkpoint["state_dict"])
                        model.load_other_parameter(checkpoint.get("other_parameter"))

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
                    arr = np.stack(scores, axis=0)  # shape (T, batch, num_items)
                    # assume batch = 1
                    mean = arr.mean(axis=0)[0]
                    std = arr.std(axis=0)[0]
                    return mean, std

import torch
import numpy as np
import random

# `load_data_and_model` was historically exposed from different places in
# different RecBole versions. Try the common locations for compatibility.
try:
    from recbole.utils import load_data_and_model
except Exception:
    # recbole.quick_start imports optional heavy deps (ray). Instead of
    # importing that module (which may fail if ray is not installed), provide
    # a lightweight local implementation of load_data_and_model that uses
    # the core recbole APIs. This mirrors recbole.quick_start.load_data_and_model.
    def load_data_and_model(model_file):
        """Load dataset, dataloaders and a saved model from a checkpoint file.

        This implementation avoids importing `ray` and uses only core recbole
        functions that should be available when RecBole is installed.
        """
        import torch
        from logging import getLogger
        from recbole.config import Config
        from recbole.data import create_dataset, data_preparation
        # import helpers from recbole.utils (these are available in typical installs)
        from recbole.utils import init_seed, init_logger, get_model

        # Load checkpoint mapping storages to CPU to avoid CUDA-device deserialization
        # errors when running on machines without CUDA. This is safe because we will
        # move the model to the configured device after loading; the config's device
        # will be adjusted below if CUDA is not available.
        checkpoint = torch.load(model_file, map_location=torch.device('cpu'))
        config = checkpoint["config"]

        init_seed(config["seed"], config.get("reproducibility", False))
        init_logger(config)
        logger = getLogger()
        logger.info(config)

        dataset = create_dataset(config)
        logger.info(dataset)
        train_data, valid_data, test_data = data_preparation(config, dataset)

        # If the checkpoint was saved on a CUDA device but this machine doesn't
        # have CUDA available, force the config device to CPU so model.to(...) is
        # safe and consistent with how we loaded the tensors above.
        if isinstance(config.get("device"), str) and "cuda" in config.get("device", "").lower() and not torch.cuda.is_available():
            config["device"] = "cpu"

        init_seed(config["seed"] + config.get("local_rank", 0), config.get("reproducibility", False))
        model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
        model.load_state_dict(checkpoint["state_dict"])
        model.load_other_parameter(checkpoint.get("other_parameter"))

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
    arr = np.stack(scores, axis=0)  # shape (T, batch, num_items)
    # assume batch = 1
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


def run_inference(model_file, K=5, epsilon=0.1, T=10, alpha=1.0):
    config, model, dataset, train_data, valid_data, test_data = load_data_and_model(model_file=model_file)
    device = config['device']
    model = model.to(device)
    model.eval()

    hits = {'base': 0, 'ucb': 0, 'epsilon': 0}
    count = 0

    for interaction in test_data:
        interaction = {k: v.to(device) for k, v in interaction.items()}
        # Baseline
        with torch.no_grad():
            base_scores = model.full_sort_predict(interaction).cpu().numpy()[0]
        # UCB via MC dropout
        mean, std = mc_dropout_scores(model, interaction, T=T)
        ucb_scores = ucb_score(mean, std, alpha)
        # True item
        true_item = interaction['target_item'].cpu().item()
        # Top K lists
        topk_base = np.argsort(-base_scores)[:K]
        topk_ucb = np.argsort(-ucb_scores)[:K]
        # Epsilon pick
        pick = epsilon_pick(base_scores, epsilon)
        # Count hits
        if true_item in topk_base:
            hits['base'] += 1
        if true_item in topk_ucb:
            hits['ucb'] += 1
        if pick == true_item:
            hits['epsilon'] += 1
        count += 1

        # Optional: allow limiting the number of test interactions via env var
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
