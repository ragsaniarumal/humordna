import pandas as pd
from humordna.data import normalize_memotion_annotations

def test_common_memotion_columns_are_normalized(tmp_path):
    df = pd.DataFrame({
        "image_name": ["a.jpg", "b.jpg"],
        "text_corrected": ["hello", "world"],
        "overall_sentiment": ["positive", "negative"],
        "humour": ["funny", "not funny"],
        "sarcastic": ["general", "not sarcastic"],
        "offensive": ["slightly offensive", "not offensive"],
        "motivational": ["motivational", "not motivational"],
    })
    out = normalize_memotion_annotations(df, tmp_path)
    assert out["meme_id"].tolist() == ["a.jpg", "b.jpg"]
    assert out["humour_intensity"].tolist() == [1.0, 0.0]
    assert out["sentiment"].tolist() == [1.0, -1.0]
