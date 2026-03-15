#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from humordna.evaluation import (
    PERSONAS,
    simulate_learning_curve,
)
from humordna.features import load_feature_bundle
from humordna.prior import GlobalHumorPrior

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--prior", required=True)
    p.add_argument("--output", required=True)
    p.add_argument(
        "--strategy",
        choices=["random", "uncertainty"],
        default="uncertainty",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    bundle = load_feature_bundle(args.features)
    X = bundle["X"]
    semantic_start = bundle["builder"].text_dim_
    prior = GlobalHumorPrior.load(args.prior)

    rows = []
    for persona in PERSONAS:
        rows.extend(
            simulate_learning_curve(
                X,
                prior.weights,
                persona,
                semantic_start=semantic_start,
                strategy=args.strategy,
                seed=args.seed,
            )
        )

    out = pd.DataFrame(rows)
    Path(args.output).parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    out.to_csv(args.output, index=False)
    print(out.to_string(index=False))
    print(f"\nsaved {args.output}")

if __name__ == "__main__":
    main()
