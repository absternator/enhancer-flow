"""Recompute pairing diagnostics from fixed predictions or public UCI digits."""

import argparse
import hashlib
import json
from pathlib import Path

from plot_export import save_plot
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.special import softmax
from scipy.stats import rankdata, spearmanr

OUT = Path(__file__).resolve().parent / "generated"
DIGITS_SHA = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"


def center(matrix):
    m = matrix.mean(axis=0)
    return matrix - m[None, :] - matrix.mean(axis=1, keepdims=True) + m.mean()


def matrices(x):
    distances = pdist(x)
    width = np.median(distances)
    if not width:
        if distances.any():
            raise ValueError("Median bandwidth is zero for a nonconstant sample")
        return (None, None)
    kernel = squareform(np.exp(-0.5 * (distances / width) ** 2))
    np.fill_diagonal(kernel, 1)
    return center(squareform(distances)), center(kernel)


def correlation(a, c):
    if not np.ptp(a, axis=0).all() or not np.ptp(c, axis=0).all():
        return np.nan
    x, y = a - a.mean(0), c - c.mean(0)
    den = np.sqrt((x * x).sum(0) * (y * y).sum(0))
    return ((x * y).sum(0) / den).mean() if den.all() else np.nan


def metrics(a, c):
    """Rows are paired. Correlations average axes, distance/kernel methods use vectors."""
    a, c = np.asarray(a, float), np.asarray(c, float)
    if a.shape != c.shape or a.ndim != 2:
        raise ValueError("Expected matching row-by-coordinate matrices")
    e = np.abs(a - c).mean()
    s = cdist(a, c, "cityblock").mean() / c.shape[1]
    da, ka = matrices(a)
    dc, kc = matrices(c)
    dcor, hsic = np.nan, 0.0
    if da is not None and dc is not None:
        dcor = np.sqrt(max(0.0, (da * dc).mean() / np.sqrt((da * da).mean() * (dc * dc).mean())))
        hsic = (ka * kc).mean()
    return dict(
        E=e,
        S=s,
        G=s - e,
        Pearson=correlation(a, c),
        Spearman=correlation(rankdata(a, axis=0), rankdata(c, axis=0)),
        dCor=dcor,
        HSIC=hsic,
    )


def archive():
    rows = []
    for seed in (70, 71):
        path = Path(f"runs/independent_seed{seed}_w2/frontier_real.json")
        doc = json.loads(path.read_text())
        c = np.array(doc["meta"]["requests"])
        if seed == 70:
            reference = c
        np.testing.assert_array_equal(reference, c)
        for run in doc["runs"]:
            scores = metrics(run["predictions"], c)
            np.testing.assert_allclose(scores["G"], run["pairing_gain"], atol=2e-6)
            rows.append(dict(method=run["method"], nfe=run["nfe"], seed=seed, draw=run["seed"], **scores))
    frame = pd.DataFrame(rows)
    if frame.duplicated(["method", "nfe", "seed", "draw"]).any() or len(frame) != 282:
        raise ValueError("Unexpected archive")
    frame.to_csv(OUT / "metric_draws.csv", index=False)


def blocks(x):
    return x.reshape(-1, 4, 2, 4, 2).mean((2, 4)).reshape(-1, 16)


def ddim(prior, log_weights, z, steps):
    """Exact posterior mean for x_theta = cos(theta) x + sin(theta) z."""
    norm = (prior**2).sum(1)
    angles = np.linspace(np.pi / 2, 0, steps + 1)
    for i, (t, u) in enumerate(zip(angles, angles[1:])):
        alpha = np.cos(t) if i else 0.0
        logits = log_weights
        if i:
            logits = log_weights + (alpha * (z @ prior.T) - 0.5 * alpha**2 * norm) / np.sin(t) ** 2
        mean = softmax(logits, axis=1) @ prior
        eps = (z - alpha * mean) / np.sin(t)
        z = np.cos(u) * mean + np.sin(u) * eps
    return z


def exact_errors(x, requests, weights):
    """Integrate paired and shuffled losses over a finite conditional distribution."""
    paired = (weights * cdist(requests, x, "cityblock")).sum() / requests.size
    shuffled = weights.mean(axis=0) @ cdist(x, requests, "cityblock").mean(axis=1) / requests.shape[1]
    return dict(E=paired, S=shuffled, G=shuffled - paired)


def posterior_scores(samples, prior, weights):
    """Rows are requests. Match the target and Euclidean norm for both scores."""
    if len(samples) != 3:
        raise ValueError("Expected three draws")
    for i, x in enumerate(samples):
        target = (weights * cdist(x, prior)).sum(axis=1)
        within = np.linalg.norm(x - samples[(i + 1) % 3], axis=1)
        yield target, target - 0.5 * within


def exact_direct(prior, weights):
    """Point loss of direct sampling, integrating both independent draws."""
    return ((weights @ cdist(prior, prior)) * weights).sum(axis=1)


def digit_figure(requests, examples):
    """Group all four samplers by request, with shared grayscale limits."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [("1", "One step"), ("4", "Four steps"), ("16", "Sixteen steps"), ("exact", "Direct")]
    fig, ax = plt.subplots(figsize=(6.65, 2.94))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_axis_off()
    ax.set(xlim=(-1.65, 10.25), ylim=(-0.025, 5.22))

    def tile(data, left, bottom, size, width=1):
        ax.imshow(
            data.reshape(size, size),
            cmap="gray",
            vmin=0,
            vmax=1,
            extent=(left, left + width, bottom, bottom + width),
            interpolation="nearest",
        )

    for i, request in enumerate(requests[:3]):
        left = 3.54 * i
        ax.text(left + 1.88, 4.72, f"Request {i + 1}", ha="right", va="center", fontsize=9)
        tile(request, left + 2.03, 4.37, 4, 0.70)
        for k, (method, title) in enumerate(groups):
            bottom = (3 - k) * 1.075
            if i == 0:
                ax.text(-0.13, bottom + 0.5, title, ha="right", va="center", fontsize=8.5)
            for draw, images in enumerate(examples[method]):
                tile(images[i], left + 1.055 * draw, bottom, 8)
    save_plot(fig, OUT.parent / "figures/digit_samples.pdf")
    plt.close(fig)


def digits(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGITS_SHA:
        raise ValueError("Unexpected UCI archive")
    with ZipFile(path) as data:
        prior, test = [
            np.loadtxt(data.open("optdigits." + suffix), delimiter=",")[:, :64] / 16 for suffix in ("tra", "tes")
        ]
    assert prior.shape == (3823, 64) and test.shape == (1797, 64)
    requests = blocks(test) + np.random.default_rng(2026).normal(0, 0.15, (len(test), 16))
    logp = -cdist(requests, blocks(prior), "sqeuclidean") / (2 * 0.15**2)
    weights = softmax(logp, axis=1)
    exact = exact_errors(blocks(prior), requests, weights)
    pd.DataFrame([exact]).to_csv(OUT / "digit_expectation.csv", index=False)
    cdf = weights.cumsum(1)
    cdf[:, -1] = 1.0
    rows = []
    examples = {}
    scores = {}
    for method in ("mean", "1", "4", "16", "exact"):
        samples = []
        for draw in range(3):
            rng = np.random.default_rng(draw)
            if method == "exact":
                index = (cdf < np.random.default_rng(100 + draw).random((len(test), 1))).sum(1)
                x = prior[index]
            elif method == "mean":
                x = np.broadcast_to(prior.mean(0), test.shape)
            else:
                x = ddim(prior, logp, rng.normal(size=test.shape), int(method))
            samples.append(x)
            rows.append(dict(method=method, draw=draw, **metrics(blocks(x), requests)))
        examples[method] = [x[:3].copy() for x in samples]
        for space, project in [("block", blocks), ("image", np.asarray)]:
            terms = list(posterior_scores([project(x) for x in samples], project(prior), weights))
            point, energy = np.array(terms).mean(axis=0)
            scores[f"{method}_{space}_point"] = point
            scores[f"{method}_{space}_energy"] = energy
            if method == "exact":
                direct = exact_direct(project(prior), weights)
                scores[f"law_{space}_point"] = direct
                scores[f"law_{space}_energy"] = 0.5 * direct
        for i, x in enumerate(samples):
            rows[-3 + i]["spread"] = np.abs(x - samples[(i + 1) % 3]).mean()
            rows[-3 + i]["energy"] = terms[i][1].mean()
        print(method, rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "digit_draws.csv", index=False)
    np.savez_compressed(OUT / "digit_scores.npz", **scores)
    digit_figure(requests, examples)


def write_table(file, frame, names):
    lines = [
        r"\begin{tabular}{l" + "r" * len(names) + "}",
        r"\toprule",
        " & ".join(["Setting", *names.values()]) + r" \\",
        r"\midrule",
    ]
    for label, row in frame.iterrows():
        cells = [f"{row[key]:.4f}" if np.isfinite(row[key]) else "---" for key in names]
        lines.append(" & ".join([label, *cells]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / file).write_text("\n".join(lines) + "\n")


def tables():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(OUT / "metric_draws.csv")
    digits_df = pd.read_csv(OUT / "digit_draws.csv")
    assert len(df) == 282 and len(digits_df) == 15
    for frame in [df, digits_df]:
        np.testing.assert_allclose(frame.S - frame.E, frame.G, atol=1e-12)
        frame["scaled"] = frame.G / frame.S
    assert df.groupby(["method", "nfe", "seed"]).size().eq(3).all()
    agg = df.groupby(["method", "nfe"]).mean()
    assert len(agg) == 47
    names = {
        "E": "MAE",
        "S": "Shuffle",
        "G": "Gain",
        "scaled": "$G/S$",
        "Pearson": "Pearson",
        "Spearman": "Spearman",
        "dCor": "dCor",
        "HSIC": "HSIC",
    }
    methods = {
        "ar": "AR",
        "dfm": "Discrete FM",
        "diffusion": "Diffusion",
        "dirichlet_ode": "Uniform CFG",
        "dirichlet_ode_log_grid": "Log CFG",
        "dirichlet_ode_plain": "Plain ODE",
        "distilled_1step": "Distillation",
        "reflow_1step": "Reflow",
    }
    for loss, label in zip(["lmm", "bootstrap", "consistency", "endpoint"], ["LMM", "Boot", "MSE", "CE"]):
        for head in ("velocity", "endpoint"):
            methods[f"flow_map_{loss}_{head}"] = label + " " + head[0].upper()
    agg.index = [f"{methods[m]} ({k})" for m, k in agg.index]
    write_table("metrics.tex", agg.sort_values("G", ascending=False), names)
    order = {"mean": "Prior mean", "1": "One step", "4": "Four steps", "16": "Sixteen steps", "exact": "Direct"}
    d = digits_df.groupby("method").mean().loc[list(order)].rename(index=order)
    write_table("digits.tex", d, {**names, "spread": "Spread", "energy": r"Energy $\downarrow$"})
    delta = digits_df.set_index(["method", "draw"])[["E", "G"]]
    print("One minus sixteen", delta.loc["1"] - delta.loc["16"])
    print("Spearman agreement", agg.corr("spearman").G)
    print("Positive gain only", agg[agg.G > 0].corr("spearman").G, (agg.G > 0).sum())
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.25), sharey=True, layout="constrained")
    for ax, metric in zip(axes, ["Pearson", "Spearman", "dCor", "HSIC"]):
        x = agg[metric]
        ax.axhline(0, color="#84919b", lw=0.8, ls="--")
        for mask, color, marker in [(agg.G < 0, "#b94c1d", "^"), (agg.G >= 0, "#175c87", "o")]:
            ax.scatter(
                x[mask], agg.G[mask], s=16, c=color, marker=marker, alpha=0.8, edgecolors="white", linewidths=0.3
            )
        ax.set_title(f"{metric}   " + r"$r_s$" + f" = {spearmanr(x, agg.G).statistic:.2f}", fontsize=10)
        ax.tick_params(labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Pairing gain", fontsize=10)
    save_plot(fig, OUT.parent / "figures/dependence.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--digits", type=Path)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    if args.digits:
        digits(args.digits)
    if args.archive:
        archive()
    tables()
