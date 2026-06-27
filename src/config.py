# src/config.py

# === Paths to your data and model files ===
DATA_PATH = "data/products.csv"          # your skincare dataset CSV
MODEL_PATH = "data/tfidf_model.joblib"   # where TF-IDF model is saved
MATRIX_PATH = "data/product_tfidf_matrix.npz"  # TF-IDF matrix
METADATA_PATH = "data/product_metadata.parquet"  # product metadata

# === Text columns used for search indexing ===
TEXT_FIELDS = ["name", "brand", "description", "ingredients", "concerns"]

# === Behavior logging paths ===
BEHAVIOR_LOG_PATH = "data/behavior_log.csv"      # user interaction logs
USER_PROFILE_PATH = "data/user_profiles.parquet" # user preference vectors



