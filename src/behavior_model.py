import time
import pandas as pd
import os

import joblib
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics.pairwise import cosine_similarity

from .config import BEHAVIOR_LOG_PATH, MODEL_PATH, MATRIX_PATH
from .model_tf_idf import load_index

def log_interaction(user_id, query, product_id, event_type, dwell_time=None):
    """
    event_type: 'click', 'view', 'skip'
    dwell_time: seconds (float) or None
    """
    row = {
        "timestamp": time.time(),
        "user_id": user_id,
        "query": query,
        "product_id": product_id,
        "event_type": event_type,
        "dwell_time": dwell_time if dwell_time is not None else 0.0,
    }

    if os.path.exists(BEHAVIOR_LOG_PATH):
        df = pd.read_csv(BEHAVIOR_LOG_PATH)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])

    df.to_csv(BEHAVIOR_LOG_PATH, index=False)

def build_user_profile(user_id, dwell_threshold=5.0):
    """
    Builds a user preference vector using products where dwell_time > threshold
    or multiple clicks.
    """
    if not os.path.exists(BEHAVIOR_LOG_PATH):
        return None

    logs = pd.read_csv(BEHAVIOR_LOG_PATH)
    logs_user = logs[logs["user_id"] == user_id]

    if logs_user.empty:
        return None

    # Positive interactions (example rule)
    positive = logs_user[
        (logs_user["event_type"] == "click") & (logs_user["dwell_time"] >= dwell_threshold)
    ]

    if positive.empty:
        return None

    vectorizer, X, meta = load_index()

    # Map product_id -> index
    pid_to_idx = {pid: idx for idx, pid in enumerate(meta["product_id"].values)}

    indices = []
    weights = []
    for _, row in positive.iterrows():
        pid = row["product_id"]
        if pid in pid_to_idx:
            indices.append(pid_to_idx[pid])
            weights.append(1.0 + row["dwell_time"] / 10.0)  # simple weighting

    if not indices:
        return None

    # Build weighted average vector
    user_vec = sparse.csr_matrix((1, X.shape[1]))
    for idx, w in zip(indices, weights):
        user_vec += w * X[idx]

    # Normalize
    user_vec = user_vec / user_vec.sum()
    return user_vec

def rerank_with_user_profile(results_df, user_profile_vec, alpha=0.7):
    """
    results_df: output from search_tfidf with columns [product_id, full_text, score_tf_idf]
    user_profile_vec: csr_matrix shape (1, dim) or None
    alpha: weight for TF-IDF vs behavior (0–1)
    """
    # If no profile yet, just return TF-IDF scores
    if user_profile_vec is None:
        results_df["score_final"] = results_df["score_tf_idf"]
        return results_df

    vectorizer, X, meta = load_index()

    # Map product_id -> index in the TF-IDF matrix
    pid_to_idx = {pid: idx for idx, pid in enumerate(meta["product_id"].values)}

    # Get the row indices in X for the products in results_df
    indices = [pid_to_idx[pid] for pid in results_df["product_id"]]
    product_vecs = X[indices]

    # Similarity between user preference vector and each product vector
    sims_user = cosine_similarity(user_profile_vec, product_vecs).ravel()
    results_df["score_behavior"] = sims_user

    # Hybrid score: α * TF-IDF + (1 - α) * behavior similarity
    results_df["score_final"] = (
        alpha * results_df["score_tf_idf"] +
        (1 - alpha) * results_df["score_behavior"]
    )

    # Sort by final personalized score
    results_df = results_df.sort_values("score_final", ascending=False)
    return results_df




