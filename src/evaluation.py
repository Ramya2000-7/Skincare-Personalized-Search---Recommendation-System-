# src/evaluation.py

import numpy as np
import pandas as pd

def precision_at_k(relevances, k):
    """
    relevances: list of relevance scores in ranked order
    k: cutoff rank
    """
    return np.mean(np.array(relevances[:k]) > 0)

def recall_at_k(relevances, k, total_relevant):
    """
    total_relevant: number of truly relevant documents for this query
    """
    return np.sum(np.array(relevances[:k]) > 0) / max(total_relevant, 1)

def dcg_at_k(relevances, k):
    rel = np.asarray(relevances, dtype=float)[:k]
    if rel.size:
        return rel[0] + np.sum(rel[1:] / np.log2(np.arange(2, rel.size + 1)))
    return 0.0

def ndcg_at_k(relevances, k):
    dcg = dcg_at_k(relevances, k)
    ideal = sorted(relevances, reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg / idcg if idcg > 0 else 0.0
