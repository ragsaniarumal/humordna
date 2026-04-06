import numpy as np
from humordna.active import select_uncertain_pair
from humordna.preference import PersonalizedPreferenceModel

def test_uncertain_pair_is_valid():
    X = np.eye(5)
    model = PersonalizedPreferenceModel(
        np.zeros(5)
    )
    rng = np.random.default_rng(2)
    a, b = select_uncertain_pair(
        model,
        X,
        rng,
        n_candidate_pairs=5,
    )
    assert 0 <= a < len(X)
    assert 0 <= b < len(X)
    assert a != b
