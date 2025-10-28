# recbole_mod/adversarial.py

import random

def perturb_last(session_items, item_pool):
    """
    session_items: list or sequence of item IDs (internal tokens)
    item_pool: full list of possible item IDs
    Returns a perturbed session (copy) with last item replaced randomly.
    """
    pert = list(session_items)
    if len(pert) > 0:
        pert[-1] = random.choice(item_pool)
    return pert
