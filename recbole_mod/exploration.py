# exploration.py

import torch
import numpy as np
import random

def enable_mc_dropout(model):
    """Enable dropout layers during inference (so they stay stochastic)."""
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()

def mc_dropout_scores(model, interaction, T=10):
    """
    Run T stochastic forward passes with dropout,
    return (mean_scores, std_scores) as numpy arrays.
    """
    enable_mc_dropout(model)
    all_scores = []
    with torch.no_grad():
        for _ in range(T):
            sc = model.full_sort_predict(interaction)
            all_scores.append(sc.cpu().numpy())
    arr = np.stack(all_scores, axis=0)  # shape (T, num_items)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    return mean, std

def ucb_score(mean_scores, std_scores, alpha=1.0):
    """Compute UCB style score = mean + alpha * std."""
    return mean_scores + alpha * std_scores

def epsilon_greedy_pick(scores, epsilon, candidate_indices=None):
    """
    Given scores (numpy array), pick an index via epsilon greedy.
    If candidate_indices is provided, sample / argmax among them.
    """
    if candidate_indices is None:
        candidate_indices = list(range(len(scores)))
    if random.random() < epsilon:
        return random.choice(candidate_indices)
    else:
        # exploit: pick max among full scores
        return int(np.argmax(scores))
