import torch
import numpy as np
from functools import lru_cache

@lru_cache(None)
def _dcg_weights(k: int) -> np.ndarray:
    return 1 / np.log2(np.arange(2, k + 2))

def _eval_batch(model, users, k: int) -> tuple:
    dcg_w = _dcg_weights(k)
    scores = model.predict(users)
    training_data = model.graph.training_data
    for j, u in enumerate(users):
        if training_data[u] is not None:
            scores[j, training_data[u]] = float('-inf')
    topk = torch.topk(scores, k, 1)[1].tolist()
    recall = precision = ndcg = hit_ratio = 0.0
    for i, u in enumerate(users):
        pred_list = topk[i]
        pred = set(pred_list)
        true = model.graph.test_set[u]
        hits = len(pred & true)
        recall += hits / len(true)
        precision += hits
        idcg = dcg_w[:min(len(true), k)].sum()
        dcg = sum(dcg_w[pos] for pos, item in enumerate(pred_list) if item in true)
        if idcg > 0:
            ndcg += dcg / idcg
        if hits > 0:
            hit_ratio += 1.0
    return recall, precision, ndcg, hit_ratio

def evaluate(model, k: int = 20, batch_size: int = 100) -> dict:
    users = [u for u in range(model.graph.user_num) if model.graph.test_set[u]]
    n = len(users)
    recall = precision = ndcg = hit_ratio = 0.0
    for i in range(0, n, batch_size):
        batch_users = users[i:i + batch_size]
        r, p, ndcg_batch, hr_batch = _eval_batch(model, batch_users, k)
        recall += r
        precision += p
        ndcg += ndcg_batch
        hit_ratio += hr_batch
    return {'recall': recall / n, 'precision': precision / (n * k), 'ndcg': ndcg / n, 'hit_ratio': hit_ratio / n}
