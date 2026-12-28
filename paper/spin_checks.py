"""Recompute the separate spin-chain study from saved summaries."""

from pathlib import Path
import json

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import t

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HOME = Path(__file__).resolve().parent
GEN = HOME / "generated"
LAGS = [1, 2, 4, 8, 16]
NAMES = {
    "left": "Left",
    "pooled": "Pooled",
    "sine": "Sine",
    "joint": "Joint",
    "combined": "Combined",
    "priority": "Priority",
}


def spins():
    rows = []
    folder = HOME.parent / "research/spin_distillation/8818"
    for r in (2, 4, 8):
        data = json.loads((folder / f"radius_{r}.json").read_text())
        assert data["config"] == dict(radius=r, length=64, strength=2, requests=512, draws=64)
        assert [x["rep"] for x in data["trials"]] == list(range(100, 120))
        for x in data["trials"]:
            assert max(c["gap"] for c in x["certificates"].values()) <= 1e-8
            for split in ("matched", "stress"):
                results = x["results"][split]
                assert set(results) == set(NAMES)
                for d in LAGS:
                    lag = f"lag_{d}"
                    assert results["priority"][lag] <= results["left"][lag] + 1e-10
                    if d > 2 * r:
                        assert np.ptp([v[lag] for v in results.values()]) < 1e-10
                    if d == 2 * r:
                        assert results["priority"][lag] > results["pooled"][lag]
                for m, v in results.items():
                    np.testing.assert_allclose(v["mean_deficit"], np.mean([v[f"lag_{d}"] for d in LAGS]))
                    rows.append(dict(radius=r, split=split, method=m, rep=x["rep"], **v))
    frame = pd.DataFrame(rows)
    mean = frame.groupby(["radius", "split", "method"]).mean(numeric_only=True)
    lines = [
        r"\begin{tabular}{l*{6}{r}}",
        r"\toprule",
        r"& \multicolumn{3}{c}{Matched} & \multicolumn{3}{c}{Stress} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Decoder & $r=2$ & $r=4$ & $r=8$ & $r=2$ & $r=4$ & $r=8$ \\",
    ]
    for metric, title in [("mmd2", r"Conditional $\mathrm{MMD}^2$"), ("mean_deficit", "Mean correlation deficit")]:
        lines.extend([r"\midrule", r"\multicolumn{7}{l}{\emph{" + title + r"}} \\"])
        for m, label in NAMES.items():
            cells = [label]
            for split in ("matched", "stress"):
                for r in (2, 4, 8):
                    vals = mean.loc[(r, split), metric]
                    s = f"{vals[m]:.6f}"
                    cells.append(r"\textbf{" + s + "}" if vals[m] == vals.min() else s)
            lines.append(" & ".join(cells) + r" \\")
    (GEN / "spin.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]))
    subset = frame[(frame.radius == 4) & (frame.split == "matched")]
    paired = subset.pivot(index="rep", columns="method", values="mmd2")
    diff = paired.priority - paired.pooled
    print(
        "Primary paired difference, CI, wins, reduction (%)",
        diff.mean(),
        t.interval(0.95, 19, loc=diff.mean(), scale=diff.sem()),
        sum(diff < 0),
        -100 * diff.mean() / paired.pooled.mean(),
    )
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 1.88), layout="constrained")
    for ax, split, title in zip(axes, ("matched", "stress"), ("Matched", "Stress")):
        for name, color, marker in [("pooled", "#aa5315", "s"), ("priority", "#006a71", "o")]:
            vals = mean.loc[(4, split, name), [f"lag_{d}" for d in LAGS]]
            ax.plot(
                range(5),
                vals,
                color=color,
                marker=marker,
                label=NAMES[name],
                lw=1.5,
                ms=4,
                mfc="white" if name == "pooled" else color,
            )
        ax.set_xticks(range(5), LAGS)
        ax.set_xlabel("Lag (sites)", fontsize=9, labelpad=1)
        ax.set_title(title, loc="left", fontsize=10)
        ax.tick_params(labelsize=8, length=0)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Correlation deficit", fontsize=9)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(HOME / "figures/spin_lags.pdf")
    plt.close(fig)


if __name__ == "__main__":
    spins()
