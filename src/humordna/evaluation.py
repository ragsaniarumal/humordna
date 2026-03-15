from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from .active import (
    select_random_pair,
    select_uncertain_pair,
)
from .preference import PersonalizedPreferenceModel

PERSONAS = {
    # [sentiment, humour, sarcasm, offensive, motivational]
    "sarcasm_fan": np.array([0.0, 0.6, 1.3, 0.1, -0.4]),
    "wholesome": np.array([1.0, 0.7, -0.4, -1.2, 1.1]),
    "edgy": np.array([-0.2, 0.6, 0.7, 1.2, -0.5]),
    "positive_humor": np.array([1.1, 1.1, 0.2, -0.5, 0.3]),
    "low_offense": np.array([0.4, 0.7, 0.1, -1.5, 0.2]),
}

def make_persona_weights(
    prior_weights,
    persona_name,
    semantic_start,
):
    prior = np.asarray(
        prior_weights,
        dtype=float,
    )
    direction = np.zeros_like(prior)
    semantic = PERSONAS[persona_name]
    end = semantic_start + len(semantic)
    if end > len(direction):
        raise ValueError(
            "semantic feature slice exceeds feature dimension"
        )
    direction[semantic_start:end] = semantic
    scale = max(
        np.linalg.norm(prior),
        1.0,
    ) * 1.20
    norm = max(
        np.linalg.norm(direction),
        1e-12,
    )
    return prior + scale * direction / norm

def oracle_choice(x_a, x_b, persona_w):
    return (
        "a"
        if float(np.asarray(x_a) @ persona_w)
        >= float(np.asarray(x_b) @ persona_w)
        else "b"
    )

def heldout_pair_accuracy(
    model,
    X,
    persona_w,
    pairs,
):
    correct = 0
    for a, b in pairs:
        pred = (
            "a"
            if model.preference_probability(
                X[a],
                X[b],
            ) >= 0.5
            else "b"
        )
        truth = oracle_choice(
            X[a],
            X[b],
            persona_w,
        )
        correct += int(pred == truth)
    return correct / max(len(pairs), 1)

def ranking_correlation(
    model,
    X,
    persona_w,
):
    pred = model.reward(X)
    truth = np.asarray(X) @ persona_w
    if np.std(pred) < 1e-12 or np.std(truth) < 1e-12:
        return 0.0
    corr = spearmanr(pred, truth).statistic
    return float(
        0.0 if np.isnan(corr) else corr
    )

def simulate_learning_curve(
    X,
    prior_weights,
    persona_name,
    semantic_start,
    strategy="uncertainty",
    feedback_steps=(0, 5, 10, 20, 40, 80),
    heldout_pairs=400,
    candidate_pairs=100,
    seed=42,
):
    rng = np.random.default_rng(seed)
    persona_w = make_persona_weights(
        prior_weights,
        persona_name,
        semantic_start,
    )
    model = PersonalizedPreferenceModel(
        prior_weights
    )

    eval_pairs = []
    reserved = set()
    max_pairs = len(X) * (len(X) - 1) // 2
    target_pairs = min(
        int(heldout_pairs),
        max_pairs,
    )
    while len(eval_pairs) < target_pairs:
        a, b = rng.choice(
            len(X),
            size=2,
            replace=False,
        )
        pair = tuple(
            sorted((int(a), int(b)))
        )
        if pair not in reserved:
            reserved.add(pair)
            eval_pairs.append(pair)

    queried = set(reserved)
    results = []
    targets = sorted(
        set(int(x) for x in feedback_steps)
    )
    max_steps = max(targets)

    for step in range(max_steps + 1):
        if step in targets:
            results.append(
                {
                    "persona": persona_name,
                    "strategy": strategy,
                    "feedback": step,
                    "pairwise_accuracy": (
                        heldout_pair_accuracy(
                            model,
                            X,
                            persona_w,
                            eval_pairs,
                        )
                    ),
                    "spearman": ranking_correlation(
                        model,
                        X,
                        persona_w,
                    ),
                }
            )

        if step == max_steps:
            break

        if strategy == "uncertainty":
            a, b = select_uncertain_pair(
                model,
                X,
                rng,
                n_candidate_pairs=candidate_pairs,
                excluded=queried,
            )
        elif strategy == "random":
            a, b = select_random_pair(
                len(X),
                rng,
                excluded=queried,
            )
        else:
            raise ValueError(
                "strategy must be uncertainty or random"
            )

        queried.add(
            tuple(sorted((a, b)))
        )
        choice = oracle_choice(
            X[a],
            X[b],
            persona_w,
        )
        model.update(
            X[a],
            X[b],
            preferred=choice,
        )

    return results
