#!/usr/bin/env python
"""Create a deterministic meme-like fixture for pipeline tests only."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

TEXTS = [
    "me pretending i understood the lecture",
    "when the code works on the first try",
    "group project contribution loading",
    "monday morning has entered the chat",
    "just one more episode",
    "attendance is a social construct",
    "wifi disconnects during submission",
    "exam tomorrow productivity today zero",
]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--items", type=int, default=80)
    args = p.parse_args()

    root = Path(args.output)
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []

    for i in range(args.items):
        text = TEXTS[i % len(TEXTS)]
        img = Image.fromarray(
            rng.integers(
                50,
                210,
                size=(128, 128, 3),
                dtype=np.uint8,
            )
        )
        draw = ImageDraw.Draw(img)
        draw.rectangle(
            (5, 5, 123, 28),
            fill="white",
        )
        draw.text(
            (9, 9),
            text[:18],
            fill="black",
        )
        path = images / f"meme_{i:03d}.png"
        img.save(path)

        humour = i % 4
        sarcasm = (i * 3) % 4
        offensive = (i // 3) % 4
        motivational = i % 2
        sentiment = [-2, -1, 0, 1, 2][i % 5]

        rows.append(
            {
                "meme_id": path.name,
                "image_path": str(path),
                "text": text,
                "sentiment": sentiment,
                "humour": int(humour > 0),
                "sarcasm": int(sarcasm > 0),
                "offensive": int(offensive > 0),
                "motivational": int(
                    motivational > 0
                ),
                "humour_intensity": humour,
                "sarcasm_intensity": sarcasm,
                "offensive_intensity": offensive,
                "motivational_intensity": motivational,
            }
        )

    pd.DataFrame(rows).to_csv(
        root / "manifest.csv",
        index=False,
    )
    print(root / "manifest.csv")

if __name__ == "__main__":
    main()
