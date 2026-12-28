"""Reconstruct the four validation decisions and paired SVHN test comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
RULES = ["gain", "visible_mae", "point", "energy"]
LABELS = ["Pairing gain", "Visible MAE", "Point error", "Energy"]
METRICS = ["energy", "point", "visible_mae", "hidden_energy", "hidden_point", "spread"]
SEEDS = range(41, 46)


def choose(frame):
    f = frame.sort_index()
    return [int(f.gain.idxmax()), *(int(f[k].idxmin()) for k in RULES[1:])]


def extract(folder):
    rows, validation = {}, []
    for seed in SEEDS:
        d = folder / str(seed)
        v, t = [json.loads((d / f"{phase}.json").read_text()) for phase in ("validation", "test")]
        assert v["n"] == 5000 and t["n"] == 26032 and v["seed"] == t["seed"] == seed
        assert v["choices"] == t["choices"]
        for k, z in v["scores"].items():
            validation.append(dict(seed=seed, steps=int(k), **z))
        assert set(map(int, t["scores"])) == set(t["choices"].values())
        for k, z in t["scores"].items():
            with np.load(d / f"test_{k}_rows.npz") as data:
                a = np.column_stack([data[m] for m in METRICS])
            np.testing.assert_allclose(a.mean(0), [z[m] for m in METRICS])
            rows[f"{seed}_{k}"] = a
        f = pd.DataFrame(validation)
        assert choose(f[f.seed == seed].set_index("steps")) == [v["choices"][r] for r in RULES]
    pd.DataFrame(validation).to_csv(OUT / "svhn_validation.csv", index=False)
    np.savez_compressed(OUT / "svhn_test.npz", **rows)


def paired_bootstrap(avg):
    rng = np.random.default_rng(4918)
    n = avg.shape[1]
    data = avg.transpose(1, 0, 2).reshape(n, -1).copy()
    batches = []
    for _ in range(50):
        indices = rng.integers(n, size=(100, n))
        counts = np.array([np.bincount(x, minlength=n) for x in indices])
        batches.append(counts @ data / n)
    return np.concatenate(batches).reshape(5000, len(avg), -1)


def table(name, header, rows):
    body = [" & ".join(row) + r" \\" for row in [header, *rows]]
    lines = [
        r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}",
        r"\toprule",
        body[0],
        r"\midrule",
        *body[1:],
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (OUT / f"svhn_{name}.tex").write_text("\n".join(lines) + "\n")


def analyze():
    v = pd.read_csv(OUT / "svhn_validation.csv")
    np.testing.assert_allclose(v.shuffle - v.visible_mae, v.gain)
    choices, scores = [], []
    with np.load(OUT / "svhn_test.npz") as data:
        for seed in SEEDS:
            f = v[v.seed == seed].set_index("steps")
            assert sorted(f.index) == [1, 2, 4, 8, 16, 32, 64]
            steps = choose(f)
            choices.append(steps)
            scores.append([data[f"{seed}_{k}"] for k in steps])
    a = np.array(scores)
    assert a.shape == (5, 4, 26032, 6) and np.isfinite(a).all()
    means = a.mean(2)
    avg = means.mean(0)
    boot = paired_bootstrap(a.mean(0))
    records = []
    for i in range(3):
        for k, metric in enumerate(METRICS):
            diff = means[:, i, k] - means[:, 3, k]
            lo, hi = np.percentile(boot[:, i, k] - boot[:, 3, k], [2.5, 97.5])
            records.append(
                dict(
                    rule=RULES[i],
                    metric=metric,
                    delta=diff.mean(),
                    sd=diff.std(ddof=1),
                    lo=lo,
                    hi=hi,
                    pct=100 * (avg[i, k] / avg[3, k] - 1),
                )
            )
    pd.DataFrame(records).to_csv(OUT / "svhn_contrasts.csv", index=False)
    pd.DataFrame(avg, index=RULES, columns=METRICS).to_csv(OUT / "svhn_means.csv")
    table(
        "main",
        ["Select by", "Steps", "Point", "Energy", "Excess"],
        [
            [
                name,
                "/".join(map(str, sorted(set(steps)))),
                f"{x[1]:.4f}",
                f"{x[0]:.4f}",
                f"{100 * (x[0] / avg[3, 0] - 1):.2f}" + r"\%" if i < 3 else "---",
            ]
            for i, (name, steps, x) in enumerate(zip(LABELS, zip(*choices), avg))
        ],
    )
    table(
        "seeds",
        ["Seed", *LABELS, *LABELS, r"$\Delta$"],
        [
            [str(seed), *map(str, steps), *[f"{z:.5f}" for z in x], f"{x[0] - x[3]:.5f}"]
            for seed, steps, x in zip(SEEDS, choices, means[:, :, 0])
        ],
    )
    table(
        "sweep",
        ["Steps", "Gain", "Visible MAE", "Point", "Energy", "Hidden point", "Hidden energy", "Spread"],
        [
            [
                str(k),
                *[
                    f"{x[m]:.6f}"
                    for m in ["gain", "visible_mae", "point", "energy", "hidden_point", "hidden_energy", "spread"]
                ],
            ]
            for k, x in v.groupby("steps").mean().iterrows()
        ],
    )
    table(
        "secondary",
        ["Select by", "Visible MAE", "Hidden point", "Hidden energy", "Spread"],
        [
            [name, *[f"{x[METRICS.index(m)]:.6f}" for m in ["visible_mae", "hidden_point", "hidden_energy", "spread"]]]
            for name, x in zip(LABELS, avg)
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", type=Path)
    args = parser.parse_args()
    if args.extract:
        extract(args.extract)
    analyze()
