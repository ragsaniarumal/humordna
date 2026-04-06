import numpy as np
from humordna.preference import PersonalizedPreferenceModel

def test_preference_update_moves_probability_toward_choice():
    prior = np.zeros(3)
    model = PersonalizedPreferenceModel(
        prior,
        learning_rate=0.2,
        prior_strength=0.0,
    )
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    before = model.preference_probability(a, b)
    model.update(a, b, preferred="a")
    after = model.preference_probability(a, b)
    assert after > before
