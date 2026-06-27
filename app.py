# app.py
# Final Streamlit UI for Personalized Skincare Product Search System with Sidebar Logos

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------
# 1. Page setup
# ---------------------------
st.set_page_config(
    page_title="Personalized Skincare Search",
    page_icon="🧴",
    layout="wide"
)

# Enforce light theme & make text readable
st.markdown(
    """
    <style>
        /* Main App */
        .stApp {
            background-color: #ffffff !important;
            color: #111827 !important;
            font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: #f9fafb !important;
            color: #111827 !important;
            border-right: 1px solid #e5e7eb;
        }
        [data-testid="stSidebar"] * {
            color: #111827 !important;
        }

        /* Result Cards */
        .result-card {
            background-color: #ffffff;
            border-radius: 10px;
            border: 1px solid #e5e7eb;
            padding: 12px 16px;
            margin-bottom: 14px;
            box-shadow: 0 3px 6px rgba(0,0,0,0.04);
        }

        .tag {
            display: inline-block;
            padding: 2px 8px;
            margin-right: 4px;
            margin-bottom: 4px;
            border-radius: 999px;
            background-color: #e5e7eb;
            font-size: 0.75rem;
        }

        .tag-primary {
            background-color: #dbeafe;
        }

        .score-badge {
            display: inline-block;
            padding: 2px 6px;
            border-radius: 6px;
            background-color: #dcfce7;
            color: #166534;
            font-size: 0.75rem;
            font-weight: 500;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------
# 2. Load data & build TF-IDF engine
# ---------------------------
DATA_PATH = "data/products.csv"
TEXT_FIELDS = ["name", "brand", "description", "ingredients", "concerns"]

@st.cache_data
def load_products(path=DATA_PATH):
    df = pd.read_csv(path)
    for col in TEXT_FIELDS:
        if col in df.columns:
            df[col] = df[col].fillna("")
    if "product_id" not in df.columns:
        df["product_id"] = df.index.astype(str)
    df["product_id"] = df["product_id"].astype(str)
    return df

@st.cache_resource
def build_engine(df: pd.DataFrame):
    df = df.copy()
    df["full_text"] = (
        df["name"].fillna("") + " " +
        df["brand"].fillna("") + " " +
        df["description"].fillna("") + " " +
        df["ingredients"].fillna("") + " " +
        df["concerns"].fillna("")
    )
    vectorizer = TfidfVectorizer(stop_words="english", max_features=50000, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(df["full_text"])
    return df, vectorizer, matrix

df = load_products()
df_meta, vectorizer, tfidf_matrix = build_engine(df)

all_skin_types = sorted(
    {s.strip() for x in df_meta.get("skin_type", "").fillna("").tolist()
     for s in str(x).split(";") if s}
)
all_concerns = sorted(
    {c.strip() for x in df_meta.get("concerns", "").fillna("").tolist()
     for c in str(x).split(";") if c}
)

# ---------------------------
# 3. Click tracking for personalization
# ---------------------------
if "click_counts" not in st.session_state:
    st.session_state.click_counts = {}

def log_click(product_id: str):
    st.session_state.click_counts[product_id] = st.session_state.click_counts.get(product_id, 0) + 1

# ---------------------------
# 4. Search & personalization logic
# ---------------------------
def filter_by_facets(df_results: pd.DataFrame, skin_types, concerns):
    df_f = df_results.copy()
    if skin_types:
        df_f = df_f[df_f["skin_type"].fillna("").apply(
            lambda x: any(s in str(x).split(";") for s in skin_types)
        )]
    if concerns:
        df_f = df_f[df_f["concerns"].fillna("").apply(
            lambda x: any(c in str(x).split(";") for c in concerns)
        )]
    return df_f

def search(query: str, top_k: int = 50):
    q = query.strip().lower()
    if not q:
        return df_meta.iloc[0:0].copy()
    sims = cosine_similarity(vectorizer.transform([q]), tfidf_matrix).ravel()
    idx = np.argsort(-sims)[:top_k]
    results = df_meta.iloc[idx].copy()
    results["score_tf_idf"] = sims[idx]
    return results

def apply_personalization(results: pd.DataFrame, alpha: float = 0.8):
    clicks = st.session_state.click_counts
    if not clicks:
        results["click_bonus"] = 0.0
        results["score_final"] = results["score_tf_idf"]
        return results.sort_values("score_final", ascending=False)

    click_values = np.array([clicks.get(pid, 0) for pid in results["product_id"]], float)
    click_bonus = click_values / click_values.max() if click_values.max() > 0 else np.zeros_like(click_values)
    results["click_bonus"] = click_bonus
    results["score_final"] = alpha * results["score_tf_idf"] + (1 - alpha) * results["click_bonus"]
    return results.sort_values("score_final", ascending=False)

# ---------------------------
# 5. Sidebar with icons/logos
# ---------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    st.markdown("### 🔢 Number of Search Results")
    top_k = st.slider(
        label="Adjust how many top results to display",
        min_value=5,
        max_value=30,
        value=10,
        step=1
    )

    st.markdown("### 🧠 Enable Personalization")
    use_personalization = st.checkbox(
        label="Use click history to re-rank products",
        value=True
    )

    st.markdown("### ⚖️ TF-IDF vs Clicks Weight")
    personal_alpha = st.slider(
        label="Higher = more TF-IDF influence",
        min_value=0.5,
        max_value=0.95,
        value=0.8,
        step=0.05
    )

    st.markdown("---")

    st.markdown("### 💆‍♀️ Filter by Skin Type")
    selected_skin_types = st.multiselect(
        "Choose skin type(s)",
        options=all_skin_types,
        placeholder="Select one or more skin types"
    )

    st.markdown("### 🌿 Filter by Concerns")
    selected_concerns = st.multiselect(
        "Choose concern(s)",
        options=all_concerns,
        placeholder="Select one or more concerns"
    )

    st.markdown("---")
    st.caption("💡 Click '👍 I like this' to help personalize your results over time.")

# ---------------------------
# 6. Main content
# ---------------------------
st.title("🧴 Personalized Skincare Product Search System")
st.caption("Describe what you're looking for (e.g. *'hydrating gel for oily acne-prone skin'*).")

st.write(f"**🧾 Products in catalog:** {len(df_meta)}")
st.write(f"**💖 Items you liked this session:** {len(st.session_state.click_counts)}")

query = st.text_input("🔍 Search query", value="hydrating gel for oily acne-prone skin")

# ---------------------------
# 7. Display results
# ---------------------------
if query.strip():
    raw_results = search(query, top_k=50)
    if raw_results.empty:
        st.warning("No matches found. Try keywords like *hydrating*, *acne*, or *dry skin*.")
    else:
        filtered_results = filter_by_facets(raw_results, selected_skin_types, selected_concerns)
        if filtered_results.empty:
            st.warning("No products match your filters. Try removing some filters.")
        else:
            results = apply_personalization(filtered_results, alpha=personal_alpha) if use_personalization else filtered_results
            st.write(f"### Showing top {min(top_k, len(results))} of {len(filtered_results)} results:")
            for _, row in results.head(top_k).iterrows():
                pid = row["product_id"]
                name = row.get("name", "")
                brand = row.get("brand", "")
                desc = row.get("description", "")
                ing = row.get("ingredients", "")
                concerns_text = row.get("concerns", "")
                skin_text = row.get("skin_type", "")

                st.markdown('<div class="result-card">', unsafe_allow_html=True)
                st.subheader(f"{brand} – {name}")
                score_val = row.get("score_final", row.get("score_tf_idf", 0.0))
                st.markdown(f"Score: <span class='score-badge'>{score_val:.3f}</span>", unsafe_allow_html=True)
                if desc:
                    st.write(desc)
                if ing:
                    with st.expander("🧾 Ingredients"):
                        st.write(ing)
                tag_html = []
                for s in str(skin_text).split(";"):
                    s = s.strip()
                    if s:
                        tag_html.append(f"<span class='tag tag-primary'>Skin: {s}</span>")
                for c in str(concerns_text).split(";"):
                    c = c.strip()
                    if c:
                        tag_html.append(f"<span class='tag'>Concern: {c}</span>")
                if tag_html:
                    st.markdown(" ".join(tag_html), unsafe_allow_html=True)
                if st.button("👍 I like this", key=f"like_{pid}"):
                    log_click(pid)
                    st.success("Preference recorded!")
                st.markdown("</div>", unsafe_allow_html=True)
else:
    st.info("Enter a search query above to see product recommendations.")