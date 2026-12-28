"""Rebuild Figure 3 from saved draws or refresh the first two rows of each dataset."""

import argparse
import hashlib
from pathlib import Path

from plot_export import save_plot
from zipfile import ZipFile

import matplotlib
import numpy as np
from scipy.spatial.distance import cdist
from correspondence import DIGITS_SHA, OUT, blocks, ddim

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CACHE = OUT / "figure_samples.npz"
BUDGETS = (1, 16)


def extract(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGITS_SHA:
        raise ValueError("Unexpected UCI archive")
    with ZipFile(archive) as data:
        prior, clean = [
            np.loadtxt(data.open("optdigits." + suffix), delimiter=",")[:, :64] / 16 for suffix in ("tra", "tes")
        ]
    clean = clean[:2]
    req = blocks(clean) + np.random.default_rng(2026).normal(0, 0.15, (2, 16))
    logp = -cdist(req, blocks(prior), "sqeuclidean") / (2 * 0.15**2)
    rows = {"digits_clean": clean.reshape(2, 8, 8), "digits_request": req.reshape(2, 4, 4)}
    for n in BUDGETS:
        draws = [ddim(prior, logp, np.random.default_rng(i).normal(size=clean.shape), n) for i in range(3)]
        rows[f"digits_{n}"] = np.stack(draws).reshape(3, 2, 8, 8)
        with np.load(OUT.parents[1] / "runs/image_extension/cifar_41" / f"examples_{n}.npz") as data:
            for name, key in [("clean", "truth"), ("request", "request")]:
                x = data[key][:2]
                np.testing.assert_array_equal(rows.setdefault("cifar_" + name, x), x)
            rows[f"cifar_{n}"] = data["samples"][:3, :2]
    np.savez_compressed(CACHE, **rows)


def plot(rows):
    np.testing.assert_array_equal(rows["digits_1"][0], rows["digits_1"][1])
    np.testing.assert_array_equal(rows["digits_1"][0], rows["digits_1"][2])
    fig, ax = plt.subplots(figsize=(6.65, 2.97))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_axis_off()
    ax.set(xlim=(-2.22, 8.99), ylim=(-0.02, 4.99))
    for x, title in [(0.5, "Clean"), (1.65, "Request"), (3.98, "One step"), (7.40, "Sixteen steps")]:
        ax.text(x, 4.68, title, ha="center", va="center", fontsize=9, weight="normal")
    for key, label, res, y in [("digits", "Digits", "8 × 8", 2.28), ("cifar", "CIFAR-10", "32 × 32", 0)]:
        ax.text(-0.23, y + 1.23, label, ha="right", va="center", fontsize=9, weight="bold")
        ax.text(-0.23, y + 0.81, res, ha="right", va="center", fontsize=8.5, color="#38485a")
        for i in range(2):
            bottom = y + (1 - i) * 1.06
            tiles = [(0, rows[key + "_clean"][i]), (1.15, rows[key + "_request"][i])]
            for start, n in zip((2.42, 5.84), BUDGETS):
                tiles.extend((start + 1.06 * j, x) for j, x in enumerate(rows[f"{key}_{n}"][:, i]))
            for left, x in tiles:
                # Enlarge each pixel by an integer factor to preserve its edges in viewers.
                scale = 256 // len(x)
                tile = np.repeat(np.repeat(x.clip(0, 1), scale, axis=0), scale, axis=1)
                ax.imshow(
                    tile, extent=(left, left + 1, bottom, bottom + 1), interpolation="none", cmap="gray", vmin=0, vmax=1
                )
    ax.axhline(2.17, color="#c1c9cf", lw=0.6)
    save_plot(fig, OUT.parent / "figures/matched_samples.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path)
    args = parser.parse_args()
    if args.extract:
        extract(args.extract)
    with np.load(CACHE) as rows:
        plot(rows)
