import numpy as np
from humordna.evaluation import simulate_learning_curve

def test_simulation_produces_requested_feedback_points():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(50, 8))
    X /= np.linalg.norm(
        X,
        axis=1,
        keepdims=True,
    )
    rows = simulate_learning_curve(
        X,
        np.zeros(8),
        "wholesome",
        semantic_start=3,
        strategy="random",
        feedback_steps=(0, 3, 7),
        heldout_pairs=30,
        seed=5,
    )
    assert [r["feedback"] for r in rows] == [0, 3, 7]
    assert all(
        0 <= r["pairwise_accuracy"] <= 1
        for r in rows
    )
