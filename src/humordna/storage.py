from __future__ import annotations

from pathlib import Path
import csv
import time

FIELDS = ["timestamp", "meme_a", "meme_b", "preferred"]

def append_feedback(path, meme_a, meme_b, preferred):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": time.time(),
                "meme_a": meme_a,
                "meme_b": meme_b,
                "preferred": preferred,
            }
        )

def read_feedback(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
