#!/usr/bin/env python
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from humordna.features import (
    MemeFeatureBuilder,
    save_feature_bundle,
)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--clip")
    p.add_argument("--output", required=True)
    p.add_argument("--text-components", type=int, default=48)
    p.add_argument(
        "--max-tfidf-features",
        type=int,
        default=10000,
    )
    args = p.parse_args()

    df = pd.read_csv(args.manifest)
    clip = None

    if args.clip:
        payload = np.load(args.clip)
        ids = payload["meme_id"].astype(str)
        embeddings = payload["embeddings"]
        lookup = {
            meme_id: embeddings[i]
            for i, meme_id in enumerate(ids)
        }
        manifest_ids = df["meme_id"].astype(str).tolist()
        missing = [
            item for item in manifest_ids
            if item not in lookup
        ]
        if missing:
            raise SystemExit(
                f"CLIP file is missing {len(missing)} manifest ids"
            )
        clip = np.stack(
            [lookup[item] for item in manifest_ids]
        )

    builder = MemeFeatureBuilder(
        max_tfidf_features=args.max_tfidf_features,
        text_components=args.text_components,
    )
    X = builder.fit_transform(df, clip)
    save_feature_bundle(args.output, df, X, builder)

    print(f"feature matrix: {X.shape}")
    print(f"saved {args.output}")

if __name__ == "__main__":
    main()
