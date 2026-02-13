#!/usr/bin/env python
from __future__ import annotations

import argparse

from humordna.features import load_feature_bundle
from humordna.prior import GlobalHumorPrior

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--alpha", type=float, default=10.0)
    args = p.parse_args()

    bundle = load_feature_bundle(args.features)
    manifest = bundle["manifest"]
    X = bundle["X"]
    builder = bundle["builder"]

    # Semantic order:
    # sentiment, humour, sarcasm, offensive, motivational.
    # The public humour-intensity target itself is excluded from the
    # population-prior input to avoid target leakage.
    humour_feature_index = builder.text_dim_ + 1

    prior = GlobalHumorPrior(
        alpha=args.alpha
    ).fit(
        X,
        manifest["humour_intensity"],
        exclude_indices=[humour_feature_index],
    )
    prior.save(args.output)

    scores = prior.score(X)
    print(
        f"items={len(X)} feature_dim={X.shape[1]}"
    )
    print(
        "excluded target-derived feature index:",
        humour_feature_index,
    )
    print(
        f"population score range="
        f"{scores.min():.3f}..{scores.max():.3f}"
    )
    print(f"saved {args.output}")

if __name__ == "__main__":
    main()
