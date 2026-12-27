from itertools import product

import numpy as np

from enhancer_flow.experiments import spin_distillation as spin


def test_expected_counts_by_enumeration():
    p = np.array([0.1, 0.8, 1.0, 0.0, 0.7])
    counts = np.zeros(7)
    for state in product((False, True), repeat=len(p)):
        probability = np.prod(np.where(state, p, 1 - p))
        sizes = np.diff(np.r_[0, np.flatnonzero(~np.array(state)) + 1, len(p) + 1])
        np.add.at(counts, sizes, probability)
    np.testing.assert_allclose(spin.expected_counts(p[None]), counts)


def test_fitted_objective_and_certificate():
    counts = spin.expected_counts(np.full((1, 8), 0.7))
    target, operator = spin.statistics(counts, 2)
    models, info = spin.students(counts, 2, 2.0)
    assert all(v["gap"] <= 1e-8 for v in info.values())

    def objective(w):
        return (target * w).sum() + 2 * w.ravel() @ (operator @ w.ravel())

    w = models["combined"]
    assert objective(w) >= max(objective(models[name]) for name in ("sine", "joint", "pooled"))
    np.testing.assert_allclose(np.linalg.norm(w, axis=1), 1)
    assert np.all(w[~models["priority"]] == 0)
    # Direct computation without the sparse operator.
    manual = 0.0
    for n in range(1, len(counts)):
        embedded = np.zeros((n, n + 4))
        for i in range(n):
            embedded[i, i : i + 5] = w[spin.pattern(i, n - 1 - i, 2)]
        manual += counts[n] * (embedded.sum() / (9 * np.sqrt(n)) + 2 * (embedded[1:] * embedded[:-1]).sum() / 8)
    np.testing.assert_allclose(manual, objective(w))


def test_priority_dominates_left_per_cluster():
    for r in range(1, 6):
        offsets, mask = spin.geometry(r)
        left = np.eye(len(offsets))[mask.argmax(axis=1)]
        for n in range(2, 20):
            counts = np.r_[np.zeros(n), 1.0]
            a = spin.errors(counts, left, range(1, n), teacher="left")
            b = spin.errors(counts, mask, range(1, n), teacher="priority")
            assert all(b[k] <= a[k] + 1e-12 for k in a)
            if n > r + 1:
                assert b["lag_1"] < a["lag_1"]
                assert b["coupled_error"] < a["coupled_error"]


def test_empirical_correlations_and_finite_range():
    rng = np.random.default_rng(4400)
    p = np.array([[0.8, 0.9, 0.5, 0.9, 0.7, 0.95]])
    counts = spin.expected_counts(p)
    models, _ = spin.students(counts, 2, 2)
    bonds = rng.random((40000, 6)) < p
    noise = rng.normal(size=(len(bonds), 7))
    exact = spin.exact_sample(bonds, noise)
    full = spin.geometry(6)[1]
    refs = {
        "left": exact,
        "priority": spin.sample(bonds, noise, full),
        "pooled": spin.sample(bonds, noise, spin.normalize(full.astype(float))),
    }
    for name, w in models.items():
        out = spin.sample(bonds, noise, w)
        theory = spin.errors(counts, w, (1, 2, 5), teacher="left" if name == "left" else "pooled")
        for d in (1, 2, 5):
            reference = np.prod(spin.sliding_window_view(p[0], d), axis=1).mean()
            observed = 1 - 2 * np.mean(out[:, :-d] != out[:, d:])
            np.testing.assert_allclose(reference - observed, theory[f"lag_{d}"], atol=0.017)
            if d > 4:
                np.testing.assert_allclose(theory[f"lag_{d}"], reference)
        if name in ("left", "priority", "pooled"):
            ref = refs[name]
            np.testing.assert_allclose(theory["coupled_error"], np.mean(ref != out), atol=0.006)


def test_full_priority_teacher_is_uniform_given_the_clusters():
    # Every possible sign assignment for fixed distinct priorities.
    signs = np.array(list(product((-1, 1), repeat=5)))
    noise = signs * np.array([1, 5, 3, 4, 2])
    bonds = np.broadcast_to([True, True, False, True], (len(noise), 4))
    priority = spin.sample(bonds, noise, spin.geometry(4)[1])
    left = spin.exact_sample(bonds, noise)
    np.testing.assert_array_equal(priority, signs[:, [1, 1, 1, 3, 3]] > 0)
    assert sorted(map(tuple, left)) == sorted(map(tuple, priority))


def test_mmd_excludes_coupled_diagonal():
    x = np.array([[[1, 1], [0, 1], [0, 0]]])
    y = 1 - x

    def k(a, b):
        return np.exp(-4 * np.mean(a != b))

    expected = np.mean(
        [
            k(x[0, i], x[0, j]) + k(y[0, i], y[0, j]) - k(x[0, i], y[0, j]) - k(y[0, i], x[0, j])
            for i in range(3)
            for j in range(3)
            if i != j
        ]
    )
    np.testing.assert_allclose(spin.paired_mmd(x, y), expected)
    np.testing.assert_allclose(spin.paired_mmd(x, x), 0)


def test_repeatable_trial():
    args = dict(rep=100, length=20, radius=2, strength=2.0, requests=5, draws=4)
    assert spin.trial(**args) == spin.trial(**args)
