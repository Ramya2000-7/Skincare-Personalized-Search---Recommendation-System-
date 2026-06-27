# src/model_tf_idf.py

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse
import joblib

from .config import TEXT_FIELDS, MODEL_PATH, MATRIX_PATH, METADATA_PATH
from .data_loader import load_products
from .text_processing import combine_text_fields


def build_tfidf_index():
    df = load_products()
    df["full_text"] = df.apply(lambda row: combine_text_fields(row, TEXT_FIELDS), axis=1)

    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        stop_words="english"
    )

    X = vectorizer.fit_transform(df["full_text"])

    # save model, matrix, metadata
    joblib.dump(vectorizer, MODEL_PATH)
    sparse.save_npz(MATRIX_PATH, X)
    df[["product_id", "brand", "name", "full_text"]].to_parquet(METADATA_PATH, index=False)


def load_index():
    vectorizer = joblib.load(MODEL_PATH)
    X = sparse.load_npz(MATRIX_PATH)
    meta = pd.read_parquet(METADATA_PATH)
    return vectorizer, X, meta


def search_tfidf(query, top_k=50):
    vectorizer, X, meta = load_index()
    q_vec = vectorizer.transform([query])
    sims = cosine_similarity(q_vec, X).ravel()
    idx = np.argsort(-sims)[:top_k]
    results = meta.iloc[idx].copy()
    results["score_tf_idf"] = sims[idx]
    return results

