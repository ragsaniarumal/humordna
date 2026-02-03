#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument(
        "--model",
        default="openai/clip-vit-base-patch32",
    )
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        raise SystemExit(
            'Install vision extras: pip install -e ".[vision]"'
        ) from exc

    df = pd.read_csv(args.manifest)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = (
        CLIPModel.from_pretrained(args.model)
        .to(device)
        .eval()
    )
    processor = CLIPProcessor.from_pretrained(args.model)

    all_embeddings = []
    ids = []

    for start in range(0, len(df), args.batch_size):
        batch = df.iloc[start:start + args.batch_size]
        images = [
            Image.open(path).convert("RGB")
            for path in batch["image_path"]
        ]
        inputs = processor(
            images=images,
            return_tensors="pt",
            padding=True,
        ).to(device)
        with torch.no_grad():
            emb = model.get_image_features(**inputs)
            emb = torch.nn.functional.normalize(emb, dim=-1)

        all_embeddings.append(
            emb.cpu().numpy().astype(np.float32)
        )
        ids.extend(batch["meme_id"].astype(str).tolist())

    arr = np.concatenate(all_embeddings, axis=0)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        meme_id=np.asarray(ids),
        embeddings=arr,
    )
    print(f"embeddings: {arr.shape} -> {args.output}")

if __name__ == "__main__":
    main()
