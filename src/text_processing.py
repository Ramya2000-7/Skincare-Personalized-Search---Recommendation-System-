# src/text_processing.py

def combine_text_fields(row, fields):
    """Combine text fields into one string for TF-IDF."""
    parts = [str(row[f]) for f in fields if f in row]
    return " ".join(parts)
