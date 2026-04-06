import pandas as pd
from humordna.features import MemeFeatureBuilder

def test_feature_builder_shape():
    df = pd.DataFrame({
        "text": [
            "funny cat meme",
            "sarcastic exam joke",
            "wholesome dog",
        ],
        "sentiment": [1, -1, 2],
        "humour_intensity": [2, 3, 1],
        "sarcasm_intensity": [0, 3, 0],
        "offensive_intensity": [0, 1, 0],
        "motivational_intensity": [0, 0, 1],
    })
    X = MemeFeatureBuilder(
        text_components=2
    ).fit_transform(df)
    assert X.shape[0] == 3
    assert X.shape[1] >= 7
