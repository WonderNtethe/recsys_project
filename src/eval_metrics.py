import numpy as np
from collections import Counter


def hit_at_k(recommended_list, true_item, k):
    return int(int(true_item) in [int(x) for x in recommended_list[:k]])


def ndcg_at_k(recommended, true_item, k):
    for i, item in enumerate(recommended[:k]):
        if int(item) == int(true_item):
            return 1.0 / np.log2(i + 2)
    return 0.0


def build_item_popularity_from_dataloader(train_data, item_keys=('item_id', 'item', 'item_id_list', 'item_list')):
    """Build item popularity distribution from a RecBole train dataloader (iterable of Interactions).
    Returns (probs, ranks, catalog_size)
    """
    counts = Counter()
    total = 0
    for batch in train_data:
        if isinstance(batch, tuple):
            interaction = batch[0]
        else:
            interaction = batch
        try:
            nd = interaction.cpu().numpy()
        except Exception:
            try:
                nd = dict(interaction)
            except Exception:
                continue
        for key in item_keys:
            if key in nd:
                arr = nd[key]
                a = np.array(arr)
                if a.ndim == 2:
                    for row in a:
                        counts.update(map(int, row.tolist()))
                        total += a.shape[1]
                elif a.ndim == 1:
                    counts.update(map(int, a.tolist()))
                    total += a.shape[0]
                break
    if total == 0:
        return {}, {}, 0
    probs = {item: cnt / total for item, cnt in counts.items()}
    sorted_items = [item for item, _ in counts.most_common()]
    ranks = {item: idx + 1 for idx, item in enumerate(sorted_items)}
    return probs, ranks, len(sorted_items)


def novelty_of_recs(recs, item_probs, eps=1e-12):
    if len(recs) == 0:
        return 0.0
    vals = []
    for it in recs:
        p = item_probs.get(int(it), eps)
        vals.append(-np.log2(p))
    return float(np.mean(vals))


def coverage_of_recs(recs_list, catalog_size):
    if catalog_size == 0:
        return 0.0
    uniq = set()
    for recs in recs_list:
        uniq.update(map(int, recs))
    return float(len(uniq)) / float(catalog_size)


def avg_popularity_rank(recs, ranks, default_rank=None):
    if len(recs) == 0:
        return 0.0
    if default_rank is None:
        default_rank = max(ranks.values()) if ranks else 0
    vals = []
    for it in recs:
        vals.append(ranks.get(int(it), default_rank))
    return float(np.mean(vals))
