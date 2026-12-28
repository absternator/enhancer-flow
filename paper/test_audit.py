"""Numerical checks on the resampling unit, exact matching and coordinate audit."""

import numpy as np
import pandas as pd
from audit import OUT, calibration, contrast, distances, holm, perm_test, strata


def test_bootstrap_recomputes_both_marginals():
    a = np.array([[[0.0], [2.0], [3.0]], [[1.0], [3.0], [2.0]]])
    c = np.array([[1.0], [4.0], [2.0]])
    ids = np.array([1, 0, 1])
    weights = np.bincount(ids, minlength=3)[None, :] / len(ids)
    paired, gain = contrast(distances(a, c), weights)[0]
    x = a[:, ids, :]
    y = c[ids, :]
    np.testing.assert_allclose(paired, abs(x - y).mean())
    np.testing.assert_allclose(gain, abs(x[:, :, None, :] - y[None, None, :, :]).mean() - paired)


def test_conditioning_excludes_singletons_and_duplicate_pairs():
    c = np.array([[0, 1], [4, 1], [1, 2], [1, 2], [0, 3]])
    groups = strata(c, 0)
    assert len(groups) == 1
    np.testing.assert_array_equal(groups[0], [0, 1])
    n, g, p = perm_test(distances(c[None, :, :1], c[:, :1]), groups, count=1999)
    assert n == 2 and g == 2.0 and 0.45 < p < 0.55
    np.testing.assert_allclose(holm([0.15, 0.01, 0.02, 0.5]), [0.30, 0.04, 0.06, 0.5])


def test_calibration_partial():
    c = np.array([[0.0, 1], [1, 0], [2, 1], [3, 0]])
    bias, slope, intercept, ratio, partial = calibration(2 * c[:, 0] - 1, c, 0)
    np.testing.assert_allclose([bias, slope, intercept, ratio, partial], [0.5, 2, -1, 2, 1])


def test_signed_certificates():
    b = pd.read_csv(OUT / "bound_audit.csv")
    cols = ["method", "nfe", "seed", "draw", "scorer", "axis"]
    assert len(b) == 2256 and not b.duplicated(cols + ["rule"]).any()
    assert (b.low <= b.actual + 2e-6).all() and (b.actual <= b.high + 2e-6).all()
    assert (b.loc[b.pos, "actual"] > 0).all() and (b.loc[b.neg, "actual"] < 0).all()
    width = b.pivot(index=cols, columns="rule", values="width")
    assert (width.Clipping <= width.Jensen + 1e-10).all()
    assert (width.Clipping < width.Jensen - 1e-8).any()


def test_paired_scores_match_archived_diagnostics():
    from correspondence import metrics

    rows = pd.read_csv(OUT / "metric_draws.csv")
    with np.load(OUT / "paired_scores.npz", allow_pickle=False) as data:
        for row in rows.itertuples():
            key = f"real_{row.method}_{row.nfe}_{row.seed}_{row.draw}_v1"
            values = metrics(data[key], data["real"])
            np.testing.assert_allclose(list(values.values()), [getattr(row, k) for k in values], atol=1e-10)
