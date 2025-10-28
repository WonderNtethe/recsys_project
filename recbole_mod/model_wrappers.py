# recbole_mod/model_wrappers.py

from recbole_mod.exploration import mc_dropout_scores, ucb_combined_score, epsilon_greedy_choose

class ModelWrapper:
    """
    Wrap a RecBole model + dataset + config to provide exploration-based scoring interfaces.
    """
    def __init__(self, model, dataset, config):
        self.model = model
        self.dataset = dataset
        self.config = config
        # get item token mapping etc
        self.num_items = dataset.num_items

    def full_score(self, interaction):
        """Standard full sort prediction (no exploration)."""
        sc = self.model.full_sort_predict(interaction)
        return sc.cpu().numpy()

    def mc_ucb_score(self, interaction, T=10, alpha=1.0):
        mean, std = mc_dropout_scores(self.model, interaction, T=T)
        return ucb_combined_score(mean, std, alpha)

    def epsilon_pick(self, interaction, epsilon, candidate_indices=None):
        """
        epsilon-greedy: either random or best via full sort.
        candidate_indices: list of item indices to consider (if None, all items).
        Returns the picked item index.
        """
        scores = self.full_score(interaction)
        if candidate_indices is None:
            candidate_indices = list(range(self.num_items))
        return epsilon_greedy_choose(scores, epsilon, candidate_indices)
