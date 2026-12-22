"""Mathematical checks on synthetic arrays, independent of score archives."""

import json

import numpy as np
import pytest

from enhancer_flow.eval.coordinate_bounds import analyze, gain_floor


def test_empirical_bounds_cover_true_gains():
    rng = np.random.default_rng(12)
    for size in (1, 2, 7, 36):
        for scale in (0, 0.1, 1, 10):
            for _ in range(25):
                c = rng.integers(-3, 4, size=size)
                a = c + scale * rng.normal(size=size)
                e = abs(a - c).mean()
                jensen, bound = gain_floor(c, a.mean(), e)
                actual = abs(a[:, None] - c).mean() - e
                assert jensen <= bound + 1e-12
                assert bound <= actual + 1e-12


def test_attainability():
    c = np.array([-2, -1, 0, 1, 1, 3.0])
    a = np.clip(c, -0.5, 1.5)
    e = abs(a - c).mean()
    jensen, bound = gain_floor(c, a.mean(), e)
    assert jensen < bound
    assert bound == pytest.approx(abs(a[:, None] - c).mean() - e)


def test_rejects_inconsistent_summaries():
    with pytest.raises(ValueError):
        gain_floor([0, 1], mean=4, mae=1)


def test_archive_bounds_for_both_scorers(tmp_path):
    labels = tmp_path / "data_cache/deepstarr"
    labels.mkdir(parents=True)
    header = "Dev_log2_enrichment\tHk_log2_enrichment\n"
    (labels / "Sequences_activity_Train.txt").write_text(header + "0\t0\n2\t4\n")
    (labels / "Sequences_activity_Test.txt").write_text(header + "0\t0\n1\t2\n2\t4\n")
    # Rows 0 and 2 standardize to (-1,-1) and (1,1). One axis is predicted
    # perfectly, the other is constant. Swap their roles for the second scorer.
    row = dict(method="example", nfe=1, seed=0)
    for prefix, dev_error in [("", 0), ("secondary_", 1)]:
        scores = dict(dev_mean=0, hk_mean=0, dev_mae=dev_error, hk_mae=1 - dev_error, pairing_gain=0.5)
        row.update({prefix + key: value for key, value in scores.items()})
    frontier = tmp_path / "frontier.json"
    meta = dict(cond_mode="real", condition_indices=[0, 2])
    frontier.write_text(json.dumps(dict(meta=meta, runs=[row])))
    result = analyze(frontier, root=tmp_path).set_index("scorer")
    for scorer, expected in [("v1", [1, 0]), ("v0", [0, 1])]:
        for side in ("floor", "ceiling"):
            np.testing.assert_allclose(result.loc[scorer, [f"dev_{side}", f"hk_{side}"]].to_numpy(float), expected)
