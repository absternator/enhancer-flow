import numpy as np
import pandas as pd
from svhn_analysis import OUT, SEEDS, METRICS, RULES, choose


def test_validation_choices_and_ties():
    v = pd.read_csv(OUT / "svhn_validation.csv")
    for s in SEEDS:
        f = v[v.seed == s].set_index("steps")
        assert choose(f) == [16 if s == 44 else 8, 8, 1, 16]
    assert choose(f.sort_index(ascending=False) * 0) == [1] * 4


def test_saved_scores_and_secondary_table():
    means = pd.read_csv(OUT / "svhn_means.csv", index_col=0)
    with np.load(OUT / "svhn_test.npz") as data:
        for rule, k in zip(RULES, [8, 8, 1, 16]):
            a = np.stack([data[f"{s}_{16 if rule == 'gain' and s == 44 else k}"] for s in SEEDS])
            np.testing.assert_allclose(a.mean((0, 1)), means.loc[rule, METRICS])
            if rule == "point":
                point = a.mean(1)
            if rule == "energy":
                energy = a.mean(1)
    assert (point[:, 0] > energy[:, 0]).all() and (point[:, 1] < energy[:, 1]).all()
    lines = (OUT / "svhn_secondary.tex").read_text().splitlines()
    for line, rule in zip(lines[4:8], RULES, strict=True):
        actual = [float(x) for x in line.rstrip("\\ ").split("&")[1:]]
        expected = means.loc[rule, ["visible_mae", "hidden_point", "hidden_energy", "spread"]]
        np.testing.assert_allclose(actual, expected, atol=5e-7, rtol=0)
