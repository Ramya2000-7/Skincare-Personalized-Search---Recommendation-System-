import pandas as pd
from src.config import DATA_PATH

def load_products():
    """Load and clean skincare product data from CSV."""
    df = pd.read_csv(DATA_PATH)
    text_cols = ["name", "brand", "description", "ingredients", "concerns"]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("")
    return df

