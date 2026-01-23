from __future__ import annotations

from pathlib import Path
import re
import pandas as pd

COLUMN_ALIASES = {
    "meme_id": ["meme_id", "image_name", "image", "filename", "file_name", "id"],
    "text": ["text", "text_corrected", "corrected_text", "ocr_text", "caption"],
    "sentiment": ["sentiment", "overall_sentiment", "sentiment_label"],
    "humour": ["humour", "humor", "humour_label", "humor_label"],
    "sarcasm": ["sarcasm", "sarcastic", "sarcasm_label"],
    "offensive": ["offensive", "offense", "offensive_label"],
    "motivational": ["motivational", "motivation", "motivational_label"],
}

def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")

def find_column(df: pd.DataFrame, semantic_name: str):
    normalized = {_norm(c): c for c in df.columns}
    for candidate in COLUMN_ALIASES.get(semantic_name, [semantic_name]):
        if _norm(candidate) in normalized:
            return normalized[_norm(candidate)]
    return None

def encode_ordinal(value, kind: str) -> float:
    if pd.isna(value):
        return 0.0
    s = _norm(str(value))
    maps = {
        "humour": {
            "not_funny": 0, "not_humorous": 0, "0": 0,
            "funny": 1, "slightly": 1, "1": 1,
            "very_funny": 2, "mildly": 2, "2": 2,
            "hilarious": 3, "very": 3, "3": 3,
        },
        "sarcasm": {
            "not_sarcastic": 0, "0": 0,
            "general": 1, "slightly": 1, "1": 1,
            "twisted_meaning": 2, "mildly": 2, "2": 2,
            "very_twisted": 3, "very": 3, "3": 3,
        },
        "offensive": {
            "not_offensive": 0, "0": 0,
            "slightly_offensive": 1, "slightly": 1, "1": 1,
            "very_offensive": 2, "mildly": 2, "2": 2,
            "hateful_offensive": 3, "highly_offensive": 3, "very": 3, "3": 3,
        },
        "motivational": {
            "not_motivational": 0, "0": 0,
            "motivational": 1, "1": 1,
        },
    }
    if s in maps[kind]:
        return float(maps[kind][s])
    try:
        return float(value)
    except Exception:
        return 0.0

def sentiment_score(value) -> float:
    if pd.isna(value):
        return 0.0
    s = _norm(str(value))
    mapping = {
        "very_negative": -2.0,
        "negative": -1.0,
        "neutral": 0.0,
        "positive": 1.0,
        "very_positive": 2.0,
    }
    return mapping.get(s, 0.0)

def normalize_memotion_annotations(
    annotations: pd.DataFrame,
    image_dir: str | Path | None = None,
):
    out = pd.DataFrame(index=annotations.index)
    meme_col = find_column(annotations, "meme_id")
    text_col = find_column(annotations, "text")
    if meme_col is None:
        raise ValueError("Could not identify meme/image id column")
    if text_col is None:
        raise ValueError("Could not identify corrected meme text column")

    out["meme_id"] = annotations[meme_col].astype(str)
    out["text"] = annotations[text_col].fillna("").astype(str)

    sentiment_col = find_column(annotations, "sentiment")
    out["sentiment"] = (
        annotations[sentiment_col].map(sentiment_score)
        if sentiment_col
        else 0.0
    )

    for kind in ("humour", "sarcasm", "offensive", "motivational"):
        col = find_column(annotations, kind)
        if col:
            out[f"{kind}_intensity"] = annotations[col].map(
                lambda x, k=kind: encode_ordinal(x, k)
            )
        else:
            out[f"{kind}_intensity"] = 0.0
        out[kind] = (out[f"{kind}_intensity"] > 0).astype(int)

    if image_dir is not None:
        base = Path(image_dir)
        out["image_path"] = out["meme_id"].map(lambda x: str(base / x))
    else:
        out["image_path"] = ""

    return out.reset_index(drop=True)
