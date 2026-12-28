"""Post hoc two-fold comparison of sampling budget selection rules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from image_scores import reassigned

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
RUNS = ROOT.parent / "runs/image_extension"
RULES = ["G", "E", "image_point", "image_energy"]
STEPS = [1, 2, 4, 8, 16, 32, 64]
LABELS = {"mlp": "Fashion MLP", "fashion": "Fashion U-Net", "cifar": "CIFAR U-Net"}


def fold_scores(row):
    model, seed, steps = row
    path = RUNS / f"{model}_{seed}" / f"rows_{steps}.npz"
    with np.load(path) as data:
        requests, blocks = data["requests"], data["blocks"]
        point, energy = data["image_point"], data["image_energy"]
    assert len(requests) == 10000 and blocks.shape == (8, *requests.shape)
    indices = np.random.default_rng(4917).permutation(len(requests))
    for_fold = []
    for fold, idx in enumerate(np.split(indices, 2)):
        c = requests[idx]
        # Averaging over draws commutes with the uniform reassignment expectation.
        a = blocks[:, idx].reshape(-1, c.shape[1]).astype(float)
        e = np.abs(a.reshape(8, *c.shape) - c).mean()
        s = reassigned(a, c)
        for_fold.append(
            dict(
                model=model,
                seed=seed,
                steps=steps,
                fold=fold,
                E=e,
                S=s,
                G=s - e,
                image_point=point[idx].mean(),
                image_energy=energy[idx].mean(),
            )
        )
    return for_fold


def extract(workers):
    records = pd.read_csv(OUT / "budget_seeds.csv")[["model", "seed", "steps"]]
    with ProcessPoolExecutor(workers) as executor:
        folds = list(executor.map(fold_scores, records.itertuples(index=False, name=None)))
    pd.DataFrame([r for pair in folds for r in pair]).to_csv(OUT / "selection_folds.csv", index=False)


def evaluate(folds):
    result = []
    for (model, seed), pair in folds.groupby(["model", "seed"]):
        for fold in (0, 1):
            split = [pair[pair.fold == i].set_index("steps").sort_index() for i in (fold, 1 - fold)]
            train, test = split
            for frame in split:
                assert list(frame.index) == STEPS and np.isfinite(frame[RULES]).all().all()
            for rule in RULES:
                k = train.G.idxmax() if rule == "G" else train[rule].idxmin()
                result.append(
                    dict(model=model, seed=seed, selection_fold=fold, rule=rule, steps=k, loss=test.image_energy[k])
                )
    return pd.DataFrame(result)


def summarize():
    folds = pd.read_csv(OUT / "selection_folds.csv")
    np.testing.assert_allclose(folds.S - folds.E, folds.G)
    index = ["model", "seed", "steps"]
    original = pd.read_csv(OUT / "budget_seeds.csv").set_index(index).sort_index()
    assert len(original) == 140 and original.index.is_unique
    # The all-pairs statistic S has cross-fold terms. Only additive losses recombine.
    for metric in ["E", "image_point", "image_energy"]:
        np.testing.assert_allclose(folds.groupby(index)[metric].mean(), original[metric], atol=1e-8)
    scores = evaluate(folds)
    scores.to_csv(OUT / "selection_scores.csv", index=False)
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"Model & Gain or MAE & Point & Energy \\", r"\midrule"]
    for model, label in LABELS.items():
        group = scores[scores.model == model]
        by_seed = group.groupby(["seed", "rule"]).loss.mean().unstack()
        avg = by_seed.mean()
        steps = group.pivot(index=["seed", "selection_fold"], columns="rule", values="steps")
        assert (steps.nunique() == 1).all() and steps.G.equals(steps.E)
        cells = [f"{steps[k].iloc[0]} ({avg[k]:.3f})" for k in ("G", "image_point", "image_energy")]
        lines.append(" & ".join([label, *cells]) + r" \\")
        print(label, group.groupby(["rule", "steps"]).size(), avg, 100 * (avg / avg.image_energy - 1), sep="\n")
        print("Gain excess range by seed", (by_seed.G - by_seed.image_energy).agg(["min", "max"]))

    (OUT / "selection.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.extract:
        extract(args.workers)
    summarize()
