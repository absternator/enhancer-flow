from itertools import combinations

import numpy as np
from scipy.spatial.distance import cdist

from image_scores import contrasts, outcome_scores, pool, reassigned, SCORES


def test_image_loss():
    rng = np.random.default_rng(77)
    draws = rng.normal(size=(8, 9, 196))
    clean = rng.normal(size=(9, 196))
    blocks = pool(draws)
    np.testing.assert_allclose(blocks[0, 0, 0], draws[0, 0, [0, 1, 14, 15]].mean())
    assert blocks.shape == (8, 9, 49)
    np.testing.assert_allclose(
        reassigned(blocks[0], pool(clean)), cdist(blocks[0], pool(clean), "cityblock").mean() / 49
    )
    point, energy, spread = outcome_scores(draws, clean)
    for i, y in enumerate(clean):
        x = draws[:, i]
        p = cdist(x, [y]).mean()
        pairs = list(combinations(x, 2))
        expected = p - np.mean([np.linalg.norm(a - b) for a, b in pairs]) / 2
        np.testing.assert_allclose(
            [point[i], energy[i], spread[i]], [p, expected, np.abs(np.diff(pairs, axis=1)).mean()]
        )


def test_shared_bootstrap():
    base = np.arange(16).reshape(2, 8)
    scores = {m: {k: base + shift for k in SCORES} for m, shift in [("1", 2), ("16", 0)]}
    df = contrasts("test", scores, [("1", "16")], 1)
    np.testing.assert_allclose(df[["estimate", "low", "high", "seed_min", "seed_max"]], 2)


def test_shuffling_cancels_variation():
    from itertools import permutations

    rng = np.random.default_rng(21)
    draws = rng.normal(size=(4, 5, 3))
    targets = rng.normal(size=(5, 3))
    original = np.array(outcome_scores(draws, targets)[:2]).mean(axis=1)
    for perm in permutations(range(len(targets))):
        shuffled = np.array(outcome_scores(draws, targets[list(perm)])[:2]).mean(axis=1)
        point_gain, energy_gain = shuffled - original
        np.testing.assert_allclose(point_gain, energy_gain, atol=1e-12)


def test_binary_example():
    p = np.array([0.25, 0.75])
    for r in [0, 0.125, 0.25, 0.5]:
        q = np.array([0.5 - r, 0.5 + r])
        # Evaluate expected point cost and pair term by enumerating the binary outcomes.
        point = q[:, None] * (1 - p) + (1 - q[:, None]) * p
        energy = point - (q * (1 - q))[:, None]
        paired = energy.diagonal().mean()
        np.testing.assert_allclose(paired, 3 / 16 + (r - 0.25) ** 2)
        np.testing.assert_allclose(energy.mean() - paired, r / 2)


def test_selection_uses_only_opposite_fold_for_scoring():
    import pandas as pd
    from budget_selection import STEPS, evaluate

    rows = []
    for fold, best in enumerate([1, 64]):
        for k in STEPS:
            error = abs(k - best)
            rows.append(
                dict(
                    model="example",
                    seed=1,
                    fold=fold,
                    steps=k,
                    G=-error,
                    E=error,
                    image_point=error,
                    image_energy=error,
                )
            )
    scores = evaluate(pd.DataFrame(rows))
    assert len(scores) == 8 and (scores.loss == 63).all()
    np.testing.assert_array_equal(scores.steps, [1] * 4 + [64] * 4)


def test_stacked_draws_shuffle():
    rng = np.random.default_rng(77)
    draws = rng.normal(size=(8, 11, 3))
    requests = rng.normal(size=(11, 3))
    direct = np.mean([cdist(x, requests, "cityblock").mean() / 3 for x in draws])
    np.testing.assert_allclose(reassigned(draws.reshape(-1, 3), requests), direct)
