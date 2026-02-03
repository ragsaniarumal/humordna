from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, normalize

SEMANTIC_COLUMNS = [
    "sentiment",
    "humour_intensity",
    "sarcasm_intensity",
    "offensive_intensity",
    "motivational_intensity",
]

class MemeFeatureBuilder:
    def __init__(self, max_tfidf_features=10000, text_components=48, seed=42):
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            max_features=max_tfidf_features,
            sublinear_tf=True,
        )
        self.text_components = int(text_components)
        self.seed = int(seed)
        self.svd = None
        self.semantic_scaler = StandardScaler()
        self.clip_scaler = StandardScaler()
        self.has_clip = False
        self.text_dim_ = None

    def fit_transform(self, manifest: pd.DataFrame, clip_embeddings=None):
        text_matrix = self.vectorizer.fit_transform(
            manifest["text"].fillna("").astype(str)
        )
        max_components = max(
            1,
            min(
                self.text_components,
                max(text_matrix.shape[0] - 1, 1),
                max(text_matrix.shape[1] - 1, 1),
            ),
        )
        if text_matrix.shape[1] > 1:
            self.svd = TruncatedSVD(
                n_components=max_components,
                random_state=self.seed,
            )
            text_features = self.svd.fit_transform(text_matrix)
        else:
            self.svd = None
            text_features = text_matrix.toarray()

        self.text_dim_ = int(text_features.shape[1])

        semantic = (
            manifest.reindex(columns=SEMANTIC_COLUMNS, fill_value=0)
            .fillna(0)
            .to_numpy(float)
        )
        semantic = self.semantic_scaler.fit_transform(semantic)

        parts = [text_features, semantic]
        if clip_embeddings is not None:
            clip_embeddings = np.asarray(clip_embeddings, dtype=float)
            if len(clip_embeddings) != len(manifest):
                raise ValueError("CLIP embedding row count must match manifest")
            parts.append(self.clip_scaler.fit_transform(clip_embeddings))
            self.has_clip = True

        X = np.concatenate(parts, axis=1).astype(np.float32)
        return normalize(X).astype(np.float32)

    def transform(self, manifest: pd.DataFrame, clip_embeddings=None):
        text_matrix = self.vectorizer.transform(
            manifest["text"].fillna("").astype(str)
        )
        text_features = (
            self.svd.transform(text_matrix)
            if self.svd is not None
            else text_matrix.toarray()
        )
        semantic = (
            manifest.reindex(columns=SEMANTIC_COLUMNS, fill_value=0)
            .fillna(0)
            .to_numpy(float)
        )
        semantic = self.semantic_scaler.transform(semantic)

        parts = [text_features, semantic]
        if self.has_clip:
            if clip_embeddings is None:
                raise ValueError("This feature builder was fit with CLIP embeddings")
            parts.append(
                self.clip_scaler.transform(
                    np.asarray(clip_embeddings, dtype=float)
                )
            )
        X = np.concatenate(parts, axis=1).astype(np.float32)
        return normalize(X).astype(np.float32)

def save_feature_bundle(path, manifest, X, builder):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "manifest": manifest.reset_index(drop=True),
            "X": X,
            "builder": builder,
        },
        path,
    )

def load_feature_bundle(path):
    return joblib.load(path)
