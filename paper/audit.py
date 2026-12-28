"""Retrospective request-level checks. No models, sequence data or training."""

import argparse
import json
import sys
from pathlib import Path

from plot_export import save_plot

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
OUT = HERE / "generated"
sys.path.insert(0, str(HERE.parent))
from enhancer_flow.eval.coordinate_bounds import gain_floor  # noqa: E402

MODELS = {"Distillation": ("distilled_1step", 1), "FM 1": ("dfm", 1), "FM 4": ("dfm", 4)}
SCORERS = {"v1": "", "v0": "secondary_"}
AXES = ["Dev", "Hk"]
KEY = ["method", "nfe", "seed", "draw", "scorer"]


def extract():
    """Export numeric evaluation records only. Preserve seed 69's original summaries."""
    records, arrays = [], {}
    for mode in ("real", "repeat"):
        for seed in (69, 70, 71):
            source = "paper" if seed == 69 and mode == "real" else "independent"
            path = HERE.parent / f"runs/{source}_seed{seed}_w2/frontier_{mode}.json"
            doc = json.loads(path.read_text())
            meta = doc["meta"]
            assert meta["split"] == "test" and meta["cond_mode"] == "real"
            idx = np.array(meta["condition_indices"])
            assert len(np.unique(idx)) == len(idx) == 512
            np.testing.assert_array_equal(arrays.setdefault(mode + "_idx", idx), idx)
            if seed == 69 and mode == "repeat":
                continue
            if seed != 69:
                c = np.array(meta["requests"])
                np.testing.assert_array_equal(arrays.setdefault(mode, c), c)
            for r in doc["runs"]:
                setting = r["method"], r["nfe"]
                if mode == "repeat" and setting not in MODELS.values():
                    continue
                for scorer, p in SCORERS.items():
                    key = (*setting, seed, r["seed"], scorer)
                    if mode == "real":
                        vals = [
                            r[p + k]
                            for k in ("on_target_mae", "pairing_gain", "dev_mean", "hk_mean", "dev_mae", "hk_mae")
                        ]
                        records.append([*key, *vals])
                    if seed != 69 and (mode == "real" or setting in MODELS.values()):
                        a = np.asarray(r[p + "predictions"], float)
                        assert a.shape == c.shape == (512, 2) and np.isfinite(a).all()
                        arrays[mode + "_" + "_".join(map(str, key))] = a
    frame = pd.DataFrame(records, columns=KEY + ["E", "G", "Dev_mean", "Hk_mean", "Dev_mae", "Hk_mae"])
    assert len(frame) == 846 and not frame.duplicated(KEY).any()
    frame.to_csv(OUT / "audit_inputs.csv", index=False)
    np.savez_compressed(OUT / "paired_scores.npz", **arrays)


def distances(a, c):
    """Rows are requests, columns are candidate assignments. Average over draws."""
    return sum(cdist(x, c, "cityblock") for x in a) / (len(a) * c.shape[1])


def contrast(d, weights):
    """E and G from a loss difference matrix with normalized resampling weights."""
    e = weights @ np.diag(d)
    s = ((weights @ d) * weights).sum(axis=1)
    return np.column_stack([e, s - e])


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(1, adjusted[np.argsort(order)])


def perm_test(d, groups, count=9999):
    """One-sided permutation test for lower loss. Apply one permutation to all draws."""
    rng = np.random.default_rng(202612)
    null = np.zeros(count)
    expected = observed = 0.0
    size = 0
    for ids in groups:
        b = d[np.ix_(ids, ids)]
        n = len(ids)
        size += n
        expected += b.sum() / n
        observed += np.trace(b)
        for start in range(0, count, 500):
            section = null[start : start + 500]
            perm = rng.permuted(np.broadcast_to(np.arange(n), (len(section), n)), axis=1)
            section += b[np.arange(n), perm].sum(axis=1)
    if not size:
        raise ValueError("No exchangeable rows")
    return size, (expected - observed) / size, (1 + np.count_nonzero(null <= observed + 1e-10)) / (1 + count)


def strata(c, k):
    other = c[:, 1 - k]
    ids = [np.flatnonzero(other == x) for x in np.unique(other)]
    return [i for i in ids if np.ptp(c[i, k]) > 0]


def calibration(a, c, k):
    x, z = c[:, k], c[:, 1 - k]
    design = np.column_stack((np.ones(len(z)), z))

    def residual(y):
        return y - design @ np.linalg.lstsq(design, y, rcond=None)[0]

    slope, intercept = np.polyfit(x, a, 1)
    return [np.mean(a - x), slope, intercept, a.std() / x.std(), np.corrcoef(residual(x), residual(a))[0, 1]]


def audit_bounds(data, frame):
    rows = []
    c = data["real"]
    for row in frame[frame.seed != 69].itertuples(index=False):
        key = tuple(row[:5])
        a = data["real_" + "_".join(map(str, key))]
        floors = []
        for k, axis in enumerate(AXES):
            mean, mae = getattr(row, axis + "_mean"), getattr(row, axis + "_mae")
            np.testing.assert_allclose([mean, mae], [a[:, k].mean(), abs(a[:, k] - c[:, k]).mean()], atol=2e-6)
            floors.append(gain_floor(c[:, k], mean, mae))
        # Assess on withheld paired values only after constructing both intervals.
        g = []
        for k, axis in enumerate(AXES):
            x = a[:, k, None]
            target = c[:, k, None]
            actual = cdist(x, target, "cityblock").mean() - abs(x - target).mean()
            g.append(actual)
            for i, rule in enumerate(["Jensen", "Clipping"]):
                lo = floors[k][i]
                hi = 2 * row.G - floors[1 - k][i]
                assert lo - 2e-6 <= actual <= hi + 2e-6
                rows.append([*key, axis, rule, actual, lo, hi, hi - lo, actual - lo, lo > 1e-5, hi < -1e-5])
        np.testing.assert_allclose(np.mean(g), row.G, atol=2e-6)
    b = pd.DataFrame(rows, columns=KEY + ["axis", "rule", "actual", "low", "high", "width", "slack", "pos", "neg"])
    b.to_csv(OUT / "bound_audit.csv", index=False)
    print(b.groupby(["rule", "scorer"]).agg({"pos": "sum", "neg": "sum", "slack": "median", "width": "median"}))
    print(b.groupby("rule").agg({"pos": "sum", "neg": "sum", "slack": "median", "width": "median"}))
    pair = b.pivot(index=KEY + ["axis"], columns="rule", values="low")
    improvement = pair.Clipping - pair.Jensen
    print("improvements", (improvement > 1e-8).sum(), improvement[improvement > 1e-8].median(), improvement.max())


def predictions(data, mode, model, scorer):
    method, nfe = MODELS[model]
    return np.stack([data[f"{mode}_{method}_{nfe}_{seed}_{draw}_{scorer}"] for seed in (70, 71) for draw in range(3)])


def evaluate(data, frame):
    c = data["real"]
    n = len(c)
    # Exclude both repeated row indices and exact label pairs in the primary panel.
    idx = ~np.isin(data["repeat_idx"], data["real_idx"])
    mask = idx & (cdist(data["repeat"], c).min(axis=1) > 0)
    print("Overlapping indices", n - idx.sum(), "remaining rows", mask.sum())
    rng = np.random.default_rng(1701)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=5000) / n
    estimates, tests, diag, bins = [], [], [], []
    for scorer in SCORERS:
        groups = frame[frame.scorer == scorer].groupby(["method", "nfe", "seed"])[["E", "G"]].mean()
        losses, repeat = {}, {}
        for model in MODELS:
            a = predictions(data, "real", model, scorer)
            losses[model] = distances(a, c)
            repeat[model] = distances(predictions(data, "repeat", model, scorer)[:, mask], data["repeat"][mask])
            tests.append([scorer, model, "Joint", 1, *perm_test(losses[model], [np.arange(n)])])
            for k, axis in enumerate(AXES):
                strata_ids = strata(c, k)
                dk = distances(a[:, :, [k]], c[:, [k]])
                tests.append([scorer, model, axis, len(strata_ids), *perm_test(dk, strata_ids)])
                for draw, y in enumerate(a[:, :, k]):
                    diag.append([scorer, model, axis, 70 + draw // 3, draw % 3, *calibration(y, c, k)])
                for q, ids in enumerate(np.array_split(np.argsort(c[:, k], kind="stable"), 10)):
                    x = c[ids, k]
                    y = a[:, ids, k]
                    bins.append([scorer, model, axis, q + 1, len(ids), x.mean(), y.mean(), np.abs(y - x).mean()])
        for model in ("FM 1", "FM 4"):
            diff = losses["Distillation"] - losses[model]
            boot = contrast(diff, weights)
            point = contrast(diff, np.full((1, n), 1 / n))[0]
            d = repeat["Distillation"] - repeat[model]
            extra = contrast(d, np.full((1, len(d)), 1 / len(d)))[0]
            for i, metric in enumerate(["E", "G"]):
                seed = (groups.loc[MODELS["Distillation"]][metric] - groups.loc[MODELS[model]][metric]).values
                np.testing.assert_allclose(seed[1:].mean(), point[i], atol=2e-6)
                loo = (seed.sum() - seed) / 2
                estimates.append(
                    [
                        scorer,
                        model,
                        metric,
                        *seed,
                        loo.min(),
                        loo.max(),
                        point[i],
                        *np.quantile(boot[:, i], [0.025, 0.975]),
                        len(d),
                        extra[i],
                    ]
                )
    e = pd.DataFrame(
        estimates,
        columns=[
            "scorer",
            "vs",
            "metric",
            "s69",
            "s70",
            "s71",
            "loo_min",
            "loo_max",
            "estimate",
            "low",
            "high",
            "n_extra",
            "extra",
        ],
    )
    t = pd.DataFrame(tests, columns=["scorer", "model", "axis", "groups", "rows", "gain", "p"])
    for joint in [True, False]:
        sel = (t.axis == "Joint") == joint
        t.loc[sel, "holm"] = holm(t.loc[sel, "p"])
    cal = pd.DataFrame(
        diag, columns=["scorer", "model", "axis", "seed", "draw", "bias", "slope", "intercept", "ratio", "partial"]
    )
    dec = pd.DataFrame(bins, columns=["scorer", "model", "axis", "bin", "n", "request", "prediction", "mae"])
    for file, df in [("contrasts", e), ("permutations", t), ("calibration", cal), ("deciles", dec)]:
        df.to_csv(OUT / (file + ".csv"), index=False)
    print(e.round(5).to_string(index=False), t.round(5).to_string(index=False), sep="\n")
    print(cal.groupby(["scorer", "model", "axis"])[["bias", "slope", "ratio", "partial"]].mean().round(4))
    ranks = frame.groupby(["method", "nfe", "scorer"])[["E", "G"]].mean().unstack()
    for metric in ["E", "G"]:
        print("Scorer ranks", metric, spearmanr(ranks[metric].v0, ranks[metric].v1).statistic)
    s = pd.read_csv(OUT / "sensitivity.csv").groupby(["mode", "method", "nfe"])[["on_target_mae", "gain"]].mean()
    print(s.loc[s.index.droplevel(0).isin(MODELS.values())])


def displays():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def table(name, header, rows):
        text = [
            r"\begin{tabular}{ll" + "r" * (len(header) - 2) + "}",
            r"\toprule",
            " & ".join(header) + r" \\",
            r"\midrule",
        ]
        text.extend(" & ".join(row) + r" \\" for row in rows)
        text.extend([r"\bottomrule", r"\end{tabular}"])
        (OUT / f"{name}.tex").write_text("\n".join(text) + "\n")

    def fmt(x):
        return f"${x:.4f}$"

    def interval(lo, hi):
        return f"$[{lo:.4f}, {hi:.4f}]$"

    e = pd.read_csv(OUT / "contrasts.csv")
    table(
        "contrasts",
        [
            "Scorer",
            "Against",
            "Loss or gain",
            "69",
            "70",
            "71",
            "Omit one",
            "Paired estimate",
            "95\\% interval",
            "Other",
        ],
        [
            [
                r.scorer,
                r.vs,
                r.metric,
                *map(fmt, [r.s69, r.s70, r.s71]),
                interval(r.loo_min, r.loo_max),
                fmt(r.estimate),
                interval(r.low, r.high),
                fmt(r.extra),
            ]
            for r in e.itertuples()
        ],
    )
    t = pd.read_csv(OUT / "permutations.csv")
    cal = pd.read_csv(OUT / "calibration.csv").groupby(["scorer", "model", "axis"]).mean()
    rows = []
    for r in t.itertuples():
        if r.axis == "Joint":
            continue
        stats = cal.loc[r.scorer, r.model, r.axis]
        rows.append(
            [
                r.scorer,
                r.model,
                r.axis,
                *map(fmt, [r.gain, r.holm, stats.bias, stats.slope, stats.intercept, stats.ratio, stats.partial]),
            ]
        )
    table(
        "conditional",
        [
            "Scorer",
            "Model",
            "Axis",
            "Matched gain",
            "Adjusted $p$",
            "Bias",
            "Slope",
            "Intercept",
            "SD ratio",
            "Partial $r$",
        ],
        rows,
    )
    b = pd.read_csv(OUT / "bound_audit.csv")
    rows = []
    for (scorer, rule), group in b.groupby(["scorer", "rule"], sort=False):
        rows.append(
            [
                scorer,
                rule,
                str(len(group)),
                str(group.pos.sum()),
                str(group.neg.sum()),
                *map(fmt, [group.slack.median(), group.width.median(), group.width.quantile(0.9)]),
            ]
        )
    table(
        "validation",
        ["Scorer", "Rule", "Count", "Positive", "Negative", "Median slack", "Median width", "90th pct. width"],
        rows,
    )

    bins = pd.read_csv(OUT / "deciles.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8, 4.1), sharex=True, sharey="row", layout="constrained")
    for col, (axis, title) in enumerate(zip(AXES, ["Developmental", "Housekeeping"])):
        axes[0, col].set_title(title, fontsize=11)
        axes[0, col].plot([-1.65, 2.1], [-1.65, 2.1], color="#858b94", ls="--", lw=1, label="Identity")
        for model, color, marker in zip(MODELS, ["#125b87", "#ad4922", "#117454"], ["o", "^", "s"]):
            subset = bins[(bins.scorer == "v1") & (bins.axis == axis) & (bins.model == model)]
            for j, key in enumerate(["prediction", "mae"]):
                axes[j, col].plot(
                    subset.request, subset[key], color=color, marker=marker, markersize=4, label=model, lw=1.35
                )
        axes[1, col].set_xlabel("Mean request")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.tick_params(labelsize=9)
    axes[0, 0].set_ylabel("Mean prediction")
    axes[1, 0].set_ylabel("MAE")
    axes[0, 0].legend(fontsize=8, ncol=2, loc="upper left", frameon=False)
    save_plot(fig, HERE / "figures/calibration.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        extract()
    frame = pd.read_csv(OUT / "audit_inputs.csv")
    with np.load(OUT / "paired_scores.npz", allow_pickle=False) as data:
        audit_bounds(data, frame)
        evaluate(data, frame)
    displays()


if __name__ == "__main__":
    main()
