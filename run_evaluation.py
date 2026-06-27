# run_evaluation.py

from src.model_tf_idf import search_tfidf
from src.behavior_model import build_user_profile, rerank_with_user_profile
from src.evaluation import precision_at_k, recall_at_k, ndcg_at_k
import pandas as pd

if __name__ == "__main__":
    # Load relevance judgments
    judgments = pd.read_csv("data/relevance_judgments.csv")
    queries = judgments["query"].unique()

    for q in queries:
        df_q = judgments[judgments["query"] == q]
        rel_map = dict(zip(df_q["product_id"], df_q["relevance"]))

        # ---- Baseline: TF-IDF only ----
        base_results = search_tfidf(q, top_k=20)

        # Map ranked product_ids to their relevance scores (0 if not in rel_map)
        base_rels = [rel_map.get(pid, 0) for pid in base_results["product_id"]]

        p10_base = precision_at_k(base_rels, 10)
        r20_base = recall_at_k(base_rels, 20, total_relevant=len(df_q))
        ndcg_base = ndcg_at_k(base_rels, 10)

        print(f"Query: {q}")
        print(f"TF-IDF Only -> P@10={p10_base:.3f}, R@20={r20_base:.3f}, NDCG@10={ndcg_base:.3f}")

        # ---- Personalized model ----
        user_profile = build_user_profile(user_id="user_1")

        if user_profile is not None:
            pers_results = rerank_with_user_profile(base_results.copy(), user_profile)
            pers_rels = [rel_map.get(pid, 0) for pid in pers_results["product_id"]]

            p10_pers = precision_at_k(pers_rels, 10)
            r20_pers = recall_at_k(pers_rels, 20, total_relevant=len(df_q))
            ndcg_pers = ndcg_at_k(pers_rels, 10)

            print(
                f"Hybrid Personalized -> "
                f"P@10={p10_pers:.3f}, R@20={r20_pers:.3f}, NDCG@10={ndcg_pers:.3f}"
            )
        else:
            print("Hybrid Personalized -> No user profile yet (user_1 has no interactions).")

        print("-" * 40)

