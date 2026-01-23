#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from humordna.data import normalize_memotion_annotations

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    annotations = pd.read_csv(args.annotations)
    manifest = normalize_memotion_annotations(
        annotations,
        args.images,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output, index=False)

    print(f"memes: {len(manifest)}")
    print(
        "with humour signal:",
        int((manifest.humour_intensity > 0).sum()),
    )
    print(f"saved {args.output}")

if __name__ == "__main__":
    main()
