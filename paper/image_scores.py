"""Matched point and energy scores in two image representations."""

import argparse
from itertools import combinations
from pathlib import Path

from plot_export import save_plot

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "generated"
SEEDS = (41, 42, 43)
SPACES = ("block", "image")
SCORES = [f"{space}_{score}" for space in SPACES for score in ("point", "energy")]


def reassigned(x, c):
    """Exact MAE over all output/request pairs with linear working memory."""
    n = len(c)
    total = 0.0
    for column, target in zip(x.T, c.T, strict=True):
        y = np.sort(target)
        prefix = np.r_[0, y.cumsum()]
        k = y.searchsorted(column)
        total += ((2 * k - n) * column + prefix[-1] - 2 * prefix[k]).mean()
    return total / c.size


def outcome_scores(draws, clean):
    point = np.linalg.norm(draws - clean, axis=2).mean(axis=0)
    pairs = list(combinations(draws, 2))
    within = sum(np.linalg.norm(a - b, axis=1) for a, b in pairs) / len(pairs)
    spread = sum(np.abs(a - b).mean(axis=1) for a, b in pairs) / len(pairs)
    return point, point - 0.5 * within, spread


def pool(x):
    return x.reshape(*x.shape[:-1], 7, 2, 7, 2).mean(axis=(-1, -3)).reshape(*x.shape[:-1], 49)


def fashion_figure(folder, clean, requests):
    """First three requests and first three shared initializations, seed 41."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.65, 2.10))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_axis_off()
    ax.set(xlim=(-0.05, 12.65), ylim=(-0.05, 3.96))

    def group(label, start, width, data):
        ax.text(start + 0.5 + (len(data) - 1) * 0.535, 3.43, label, fontsize=8.5, ha="center")
        for k, samples in enumerate(data):
            for i, x in enumerate(samples[:3]):
                left, bottom = start + k * 1.07, (2 - i) * 1.085
                ax.imshow(
                    x.reshape(width, width),
                    extent=(left, left + 1, bottom, bottom + 1),
                    cmap="gray",
                    vmin=0,
                    vmax=1,
                    interpolation="nearest",
                )

    group("Request", 0, 7, [requests])
    group("Target", 1.28, 14, [clean])
    for k, (steps, label) in enumerate([(1, "One step"), (4, "Four steps"), (16, "Sixteen steps")]):
        draws = np.load(folder / f"samples_41_{steps}.npy", mmap_mode="r")
        group(label, 2.61 + 3.43 * k, 14, draws[:3])
    save_plot(fig, OUT.parent / "figures/fashion_samples.pdf")
    plt.close(fig)


def fashion(folder):
    target = np.load(folder / "targets.npz")
    clean = target["clean"].astype(float)
    c = target["requests"]
    assert clean.shape == (10000, 196) and c.shape == (10000, 49)
    fashion_figure(folder, clean, c)
    data, summary = {}, []
    for seed in SEEDS:
        for steps in (1, 4, 16):
            draws = np.load(folder / f"samples_{seed}_{steps}.npy").astype(float)
            assert draws.shape == (8, *clean.shape) and np.isfinite(draws).all()
            blocks = pool(draws)
            e = np.abs(blocks - c).mean()
            s = np.mean([reassigned(x, c) for x in blocks])
            row = dict(seed=seed, steps=steps, E=e, S=s, G=s - e)
            for space, x, y in [("block", blocks, pool(clean)), ("image", draws, clean)]:
                point, energy, spread = outcome_scores(x, y)
                for key, values in [("point", point), ("energy", energy)]:
                    data[f"{seed}_{steps}_{space}_{key}"] = values
                    row[f"{space}_{key}"] = values.mean()
            row["spread"] = spread.mean()
            summary.append(row)
            print(row, flush=True)
    np.savez_compressed(OUT / "fashion_scores.npz", **data)
    pd.DataFrame(summary).to_csv(OUT / "fashion.csv", index=False)


def contrasts(dataset, scores, comparisons, seed):
    """Share request indices across scores, methods, draws and training seeds."""
    diffs, rows = [], []
    for a, b in comparisons:
        for key in SCORES:
            # training seed by request
            delta = scores[a][key] - scores[b][key]
            means = delta.mean(axis=1)
            rows.append(
                dict(
                    dataset=dataset,
                    left=a,
                    right=b,
                    metric=key,
                    estimate=means.mean(),
                    seed_min=means.min(),
                    seed_max=means.max(),
                )
            )
            diffs.append(delta.mean(axis=0))
    diffs = np.stack(diffs, axis=1)
    n = len(diffs)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(50):
        indices = rng.integers(0, n, (100, n))
        counts = np.stack([np.bincount(i, minlength=n) for i in indices])
        boot.append(counts @ diffs / n)
    intervals = np.quantile(np.vstack(boot), [0.025, 0.975], axis=0)
    return pd.DataFrame(rows).assign(low=intervals[0], high=intervals[1])


def tables():
    digit = pd.read_csv(OUT / "digit_draws.csv").groupby("method").mean()
    f = pd.read_csv(OUT / "fashion.csv")
    assert len(f) == 9 and set(f.seed) == set(SEEDS)
    digit_rows = np.load(OUT / "digit_scores.npz")
    fashion_rows = np.load(OUT / "fashion_scores.npz")
    methods = ["mean", "1", "4", "16", "exact", "law"]
    digits = {m: {k: digit_rows[f"{m}_{k}"][None, :] for k in SCORES} for m in methods}
    fm = {str(m): {k: np.stack([fashion_rows[f"{s}_{m}_{k}"] for s in SEEDS]) for k in SCORES} for m in (1, 4, 16)}
    for space in SPACES:
        d = digits["law"][f"{space}_point"]
        r = digits["1"][f"{space}_point"]
        assert np.all(r <= d + 1e-12) and np.all(d <= 2 * r + 1e-12)
        np.testing.assert_allclose(d / 2, digits["law"][f"{space}_energy"])
        np.testing.assert_allclose(r, digits["1"][f"{space}_energy"])
    for m in methods[:-1]:
        np.testing.assert_allclose(digit.loc[m, "energy"], digits[m]["image_energy"].mean())
    for m, values in fm.items():
        for k, rows in values.items():
            np.testing.assert_allclose(rows.mean(axis=1), f[f.steps == int(m)].sort_values("seed")[k])
    for data in (digit, f):
        np.testing.assert_allclose(data.S - data.E, data.G, atol=1e-12)
    digit_pairs = [("1", "exact"), ("1", "law"), ("1", "16"), ("4", "16"), ("16", "exact")]
    results = pd.concat(
        [contrasts("Digits", digits, digit_pairs, 2701), contrasts("Fashion", fm, [("1", "16"), ("4", "16")], 2702)]
    )
    results.to_csv(OUT / "image_contrasts.csv", index=False)
    print(results.round(5).to_string(index=False))
    lines = [
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{Noisy request} & & \multicolumn{2}{c}{Clean blocks} & \multicolumn{2}{c}{Full image} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
        r"Data & Sampler & MAE $\downarrow$ & Shuffle & Gain $\uparrow$ & Spread & Point $\downarrow$ & Energy $\downarrow$ & Point $\downarrow$ & Energy $\downarrow$ \\",
    ]
    names = {"1": "One step", "4": "Four steps", "16": "Sixteen steps", "exact": "Direct"}
    for label, stats, values in [("Digits", digit, digits), ("Fashion", f.groupby("steps").mean(), fm)]:
        lines.append(r"\midrule")
        shown = stats.loc[["1", "4", "16", "exact"]] if label == "Digits" else stats
        best = {2: shown.E.idxmin(), 4: shown.G.idxmax()}
        for i, k in enumerate(SCORES):
            best[6 + i] = min((m for m in names if m in values), key=lambda m: values[m][k].mean())
        for method, name in names.items():
            if method not in values:
                continue
            row = stats.loc[method if label == "Digits" else int(method)]
            cells = [label if method == "1" else "", name]
            cells += [f"{row[k]:.4f}" for k in ("E", "S", "G", "spread")]
            cells += [f"{values[method][k].mean():.4f}" for k in SCORES]
            for col, winner in best.items():
                if str(winner) == method:
                    cells[col] = r"\textbf{" + cells[col] + "}"
            lines.append(" & ".join(cells) + r" \\")
    (OUT / "matched_images.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]))
    lines = [
        r"\begin{tabular}{rr*{8}{r}}",
        r"\toprule",
        r"Seed & Steps & MAE & Shuffle & Gain & Spread & Block point & Block energy & Image point & Image energy \\",
    ]
    for seed, rows in f.groupby("seed"):
        lines.append(r"\midrule")
        for _, row in rows.sort_values("steps").iterrows():
            cells = [str(seed), str(int(row.steps))] + [f"{row[k]:.4f}" for k in ("E", "S", "G", "spread", *SCORES)]
            lines.append(" & ".join(cells) + r" \\")
    (OUT / "fashion_seeds.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]))
    print("Exact posterior", {k: x.mean() for k, x in digits["law"].items()})
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Data & Contrast & Block point & Block energy & Image point & Image energy \\",
        r"\midrule",
    ]
    for (label, a, b), sub in results.groupby(["dataset", "left", "right"], sort=False):
        cells = [label, f"{a} $-$ " + {"exact": "direct", "law": "law"}.get(b, b)]
        for row in sub.itertuples():
            cells.append(f"$[{row.low:.4f},{row.high:.4f}]$")
        lines.append(" & ".join(cells) + r" \\")
    (OUT / "image_intervals.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fashion", type=Path)
    args = parser.parse_args()
    if args.fashion:
        fashion(args.fashion)
    tables()
