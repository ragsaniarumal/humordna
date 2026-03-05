from __future__ import annotations

import numpy as np

def candidate_pairs(
    n_items: int,
    n_pairs: int,
    rng: np.random.Generator,
    excluded=None,
):
    if n_items < 2:
        return []
    excluded = set(excluded or [])
    max_possible = n_items * (n_items - 1) // 2
    available = max_possible - len(excluded)
    target = min(int(n_pairs), max(available, 0))
    pairs = set()
    attempts = 0
    limit = max(1000, target * 50)

    while len(pairs) < target and attempts < limit:
        attempts += 1
        a, b = rng.choice(n_items, size=2, replace=False)
        pair = tuple(sorted((int(a), int(b))))
        if pair not in excluded:
            pairs.add(pair)

    if len(pairs) < target:
        for a in range(n_items):
            for b in range(a + 1, n_items):
                pair = (a, b)
                if pair not in excluded:
                    pairs.add(pair)
                    if len(pairs) == target:
                        return list(pairs)
    return list(pairs)

def select_random_pair(
    n_items: int,
    rng: np.random.Generator,
    excluded=None,
):
    pairs = candidate_pairs(
        n_items,
        1,
        rng,
        excluded=excluded,
    )
    if not pairs:
        raise ValueError("no unseen meme pairs remain")
    return pairs[0]

def select_uncertain_pair(
    model,
    X,
    rng,
    n_candidate_pairs=100,
    excluded=None,
):
    pairs = candidate_pairs(
        len(X),
        n_candidate_pairs,
        rng,
        excluded=excluded,
    )
    if not pairs:
        raise ValueError("no unseen meme pairs remain")
    uncertainty = []
    for a, b in pairs:
        p = model.preference_probability(
            X[a],
            X[b],
        )
        uncertainty.append(abs(p - 0.5))
    return pairs[int(np.argmin(uncertainty))]
