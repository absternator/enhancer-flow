"""Small checks with enumerated references for the manuscript's identities."""

from itertools import permutations, product

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax

from correspondence import blocks, center, ddim, exact_direct, exact_errors, posterior_scores, metrics


def test_permutations():
    a = np.array([[2.0, 0], [4, 3], [1, 2], [-1, 0]])
    c = np.array([[0.0, 2], [1, 2], [1, 2], [3, 4]])
    loss = cdist(a, c, "cityblock") / 2
    n = len(c)
    perm = [loss[np.arange(n), p].mean() for p in permutations(range(n))]
    stats = metrics(a, c)
    np.testing.assert_allclose(stats["S"], np.mean(perm))
    np.testing.assert_allclose(stats["G"], np.mean(perm) - perm[0])
    np.testing.assert_allclose(np.var(perm), (center(loss) ** 2).sum() / (n * n * (n - 1)))
    sq = cdist(a, c, "sqeuclidean")
    np.testing.assert_allclose(sq.mean() - sq.diagonal().mean(), 2 * ((a - a.mean(0)) * (c - c.mean(0))).sum() / n)


def test_scalar_counterexamples():
    c = np.array([[-1.0], [1.0]])
    base = metrics(c, c)
    for a, g in [(c, 1.0), (-c, -1.0), (c + 3, 0.0), (0.1 * c, 0.1)]:
        stats = metrics(a, c)
        np.testing.assert_allclose(stats["G"], g)
        for key in ["dCor", "HSIC"]:
            np.testing.assert_allclose(stats[key], base[key])
    constant = metrics(np.ones_like(c), c)
    assert constant["G"] == constant["HSIC"] == 0
    assert np.isnan(constant["Pearson"])


def test_finite_prior():
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    requests = np.array([[0.2, 0.4], [0.9, 0.1]])
    prob = np.array([[0.75, 0.25], [0.1, 0.9]])
    logp = np.log(prob)
    truth = exact_errors(x, requests, prob)
    for key in truth:
        total = sum(prob[0, i] * prob[1, j] * metrics(x[[i, j]], requests)[key] for i, j in product(range(2), repeat=2))
        np.testing.assert_allclose(truth[key], total)
    for z in (x, -x):
        np.testing.assert_allclose(ddim(x, logp, z, 1), prob @ x)
        m = prob @ x
        halfway = (m + z) / np.sqrt(2)
        post = softmax(logp - cdist(halfway, x / np.sqrt(2), "sqeuclidean"), axis=1)
        np.testing.assert_allclose(ddim(x, logp, z, 2), post @ x)
    np.testing.assert_allclose(blocks(np.arange(64).reshape(1, 64))[0, :4], [4.5, 6.5, 8.5, 10.5])


def test_energy_score():
    # Two equally weighted points at distance 5. The mean is 2.5 from either.
    prior = np.array([[0.0, 0.0], [3.0, 4.0]])
    weights = np.array([[0.5, 0.5]])
    mean = weights @ prior
    np.testing.assert_allclose(np.array(list(posterior_scores([mean] * 3, prior, weights))), 2.5)
    # Enumerate all triples to verify the distinct-pair estimator in expectation.
    estimates = []
    for triple in product(range(2), repeat=3):
        samples = [prior[[i]] for i in triple]
        estimates.append(np.array(list(posterior_scores(samples, prior, weights))).mean(axis=(0, 2)))
    np.testing.assert_allclose(np.mean(estimates, axis=0), [2.5, 1.25])
    np.testing.assert_allclose(exact_direct(prior, weights), [2.5])


def test_jensen_gap_decomposition():
    support = np.array([[-1.0], [1.0]])
    requests = np.array([[-0.5], [0.5]])
    for weights in (np.array([[0.75, 0.25], [0.25, 0.75]]), np.array([[0.25, 0.75], [0.75, 0.25]])):
        means = weights @ support
        gaps = weights @ cdist(support, requests, "cityblock") - cdist(means, requests, "cityblock")
        assert np.all(gaps >= 0)
        delta = metrics(means, requests)["G"] - exact_errors(support, requests, weights)["G"]
        np.testing.assert_allclose(delta, gaps.diagonal().mean() - gaps.mean())
