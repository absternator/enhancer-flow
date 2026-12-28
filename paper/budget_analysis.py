"""Analyse shared-request sweeps. Use --extract only with the full Slurm output."""

import argparse
from pathlib import Path

from plot_export import save_plot

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
RUNS = ROOT.parent / "runs/image_extension"
STEPS = [1, 2, 4, 8, 16, 32, 64]
KEYS = ["image_point", "image_energy", "block_point", "block_energy", "spread"]
GROUPS = {
    "MLP repeats": ("mlp", 41, 43),
    "MLP new": ("mlp", 44, 50),
    "MLP all": ("mlp", 41, 50),
    "Fashion U-Net": ("fashion", 41, 45),
    "CIFAR U-Net": ("cifar", 41, 45),
}


def subset(df, group):
    model, lo, hi = GROUPS[group]
    return df[(df.model == model) & df.seed.between(lo, hi)]


def extract():
    df = pd.read_csv(RUNS / "scores.csv")
    assert len(df) == 140 and not df.duplicated(["model", "seed", "steps"]).any()
    ref = pd.read_csv(OUT / "fashion.csv").set_index(["seed", "steps"])
    rep = subset(df, "MLP repeats").set_index(["seed", "steps"]).loc[ref.index, ref.columns]
    np.testing.assert_allclose(ref, rep, atol=1e-7)
    means = {}
    requests = {}
    for group in GROUPS:
        if group == "MLP all":
            means[group] = (3 * means["MLP repeats"] + 7 * means["MLP new"]) / 10
            continue
        rows = []
        for r in subset(df, group).sort_values(["seed", "steps"]).itertuples():
            d = RUNS / f"{r.model}_{r.seed}"
            with np.load(d / f"rows_{r.steps}.npz") as data:
                x = np.stack([data[k] for k in KEYS], axis=1)
                c = data["requests"]
            np.testing.assert_array_equal(requests.setdefault(r.model == "cifar", c), c)
            np.testing.assert_allclose(x.mean(0), [getattr(r, k) for k in KEYS])
            with np.load(d / f"examples_{r.steps}.npz") as ex:
                from image_scores import outcome_scores

                y = ex["truth"].reshape(32, -1)
                a = ex["samples"].reshape(8, 32, -1)
                np.testing.assert_allclose(np.stack(outcome_scores(a, y), axis=1), x[:32, [0, 1, 4]])
            rows.append(x)
        means[group] = np.mean(np.array(rows).reshape(-1, 7, 10000, 5), axis=0)
        print("Verified", group, flush=True)
    np.savez_compressed(OUT / "budget_requests.npz", **means)
    df.to_csv(OUT / "budget_seeds.csv", index=False)


def bootstrap(rows, seed):
    # Axis 0 indexes complete requests, preserving dependence across budgets.
    rng = np.random.default_rng(seed)
    n = len(rows)
    samples = []
    for _ in range(50):
        counts = np.stack([np.bincount(i, minlength=n) for i in rng.integers(n, size=(100, n))])
        samples.append(counts @ rows / n)
    return np.quantile(np.vstack(samples), [0.025, 0.975], axis=0)


def analyse():
    df = pd.read_csv(OUT / "budget_seeds.csv")
    np.testing.assert_allclose(df.S - df.E, df.G, atol=1e-10)
    means = np.load(OUT / "budget_requests.npz")
    pairs = [(1, 16), (4, 16), (32, 16), (64, 32)]
    results = []
    summaries = []
    winners = []
    for group in GROUPS:
        part = subset(df, group)
        _, lo, hi = GROUPS[group]
        expected = pd.MultiIndex.from_product([range(lo, hi + 1), STEPS], names=["seed", "steps"])
        assert part.set_index(["seed", "steps"]).sort_index().index.equals(expected)
        stats = part.drop(columns=["model", "seed"]).groupby("steps")
        avg = stats.mean()
        summaries.append(avg.join(stats.std().add_suffix("_sd")).assign(group=group))
        x = means[group]
        np.testing.assert_allclose(x.mean(1), avg[KEYS])
        for seed, vals in part.groupby("seed"):
            v = vals.set_index("steps")
            winners.append(dict(group=group, seed=seed, G=v.G.idxmax(), **v[KEYS[:4] + ["E"]].idxmin().to_dict()))
        deltas = np.concatenate([x[STEPS.index(a)] - x[STEPS.index(b)] for a, b in pairs], axis=1)
        ci = bootstrap(deltas, 3802 if group == "CIFAR U-Net" else 3801)
        for i, (a, b) in enumerate(pairs):
            for k in [*KEYS, "E", "S", "G"]:
                byseed = part.pivot(index="seed", columns="steps", values=k)
                diff = byseed[a] - byseed[b]
                low, high = ci[:, i * len(KEYS) + KEYS.index(k)] if k in KEYS else (np.nan, np.nan)
                results.append(
                    dict(
                        group=group,
                        a=a,
                        b=b,
                        metric=k,
                        delta=diff.mean(),
                        sd=diff.std(),
                        minimum=diff.min(),
                        maximum=diff.max(),
                        low=low,
                        high=high,
                    )
                )
    contrasts = pd.DataFrame(results)
    contrasts.to_csv(OUT / "budget_contrasts.csv", index=False)
    pd.DataFrame(winners).to_csv(OUT / "budget_winners.csv", index=False)
    summary = pd.concat(summaries).reset_index()
    summary.to_csv(OUT / "budget_summary.csv", index=False)
    print(
        contrasts.query("a==1 and b==16 and metric in ['image_point','image_energy','G']")
        .round(6)
        .to_string(index=False)
    )
    print(contrasts.query("a==32 and metric=='image_energy'").round(6).to_string(index=False))
    return summary, contrasts


def displays(summary, contrasts):
    seeds = pd.read_csv(OUT / "budget_seeds.csv")
    fig, axes = plt.subplots(3, 3, figsize=(7.25, 4.85), layout="constrained", sharex=True)
    for i, (g, title) in enumerate(
        zip(list(GROUPS)[2:], ["Fashion-MNIST\nMLP", "Fashion-MNIST\nU-Net", "CIFAR-10\nU-Net"])
    ):
        frame = subset(seeds, g)
        for j, (k, metric, color) in enumerate(
            [
                ("image_point", "Image point error ↓", "#156597"),
                ("image_energy", "Image energy loss ↓", "#b34c1a"),
                ("G", "Pairing gain ↑", "#087466"),
            ]
        ):
            ax = axes[i, j]
            y = frame.pivot(index="steps", columns="seed", values=k)
            x = np.arange(len(y))
            ax.plot(x, y.to_numpy(), lw=0.65, color=color, alpha=0.22)
            m = y.mean(axis=1).to_numpy()
            ax.plot(x, m, marker="o", ms=3, color=color, lw=1.5)
            best = np.argmax(m) if k == "G" else np.argmin(m)
            ax.scatter([best], [m[best]], s=54, facecolors="none", edgecolors="black", lw=0.9, zorder=3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8, length=2)
            ax.set_xticks(x, STEPS)
            ax.margins(x=0.08, y=0.16)
            ax.grid(axis="y", alpha=0.18)
            if not i:
                ax.set_title(metric, fontsize=10)
            if not j:
                ax.set_ylabel(title, fontsize=9)
            if i == 2:
                ax.set_xlabel("DDIM steps", fontsize=9)
    save_plot(fig, ROOT / "figures/budgets.pdf")
    plt.close(fig)
    lines = [
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Group & Steps & MAE & Shuffle & Gain & Spread & Block point & Block energy & Image point & Image energy \\",
    ]
    for group, sub in summary.groupby("group", sort=False):
        lines.append(r"\midrule")
        for r in sub.itertuples():
            cells = [group if r.steps == 1 else "", str(r.steps)]
            cells += [
                f"{v:.5f}"
                for v in (r.E, r.S, r.G, r.spread, r.block_point, r.block_energy, r.image_point, r.image_energy)
            ]
            lines.append(" & ".join(cells) + r" \\")
    (OUT / "budget_sweep.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]))
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Group & Metric & Difference & Seed SD & Seed range & Request interval \\",
    ]
    for group in GROUPS:
        lines.append(r"\midrule")
        sub = contrasts.query("group==@group and a==1 and b==16").set_index("metric")
        for k, name in [("image_point", "Point"), ("image_energy", "Energy"), ("G", "Gain")]:
            r = sub.loc[k]
            ci = "---" if k == "G" else f"$[{r.low:.5f},{r.high:.5f}]$"
            lines.append(
                " & ".join(
                    [
                        group if k == "image_point" else "",
                        name,
                        "$" + f"{r.delta:.5f}$",
                        f"{r.sd:.5f}",
                        f"$[{r.minimum:.5f},{r.maximum:.5f}]$",
                        ci,
                    ]
                )
                + r" \\"
            )
    (OUT / "budget_primary.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        extract()
    summary, contrasts = analyse()
    displays(summary, contrasts)
