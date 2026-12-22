"""Coordinate-wise lower bounds on assignment gain from aggregate batch scores.

Only uses archived metrics and tabular labels. No model or sequence data needed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def request_pairs(indices, root=ROOT):
    def read(split):
        frame = pd.read_table(root / f"data_cache/deepstarr/Sequences_activity_{split}.txt")
        return frame[["Dev_log2_enrichment", "Hk_log2_enrichment"]].to_numpy(dtype=np.float32)

    train = read("Train")
    return ((read("Test")[indices] - train.mean(0)) / (train.std(0) + 1e-8)).astype(float)


def lower_threshold(c, budget):
    # Solve mean(max(l - c, 0)) = budget using the active prefix.
    ordered = np.sort(c)
    return np.min((len(c) * budget + np.cumsum(ordered)) / np.arange(1, len(c) + 1))


def gain_floor(c, mean, mae):
    """Return Jensen and improved lower bounds for an individual coordinate."""
    c = np.asarray(c, dtype=float)
    if c.ndim != 1 or not c.size or not np.isfinite(c).all() or not np.isfinite([mean, mae]).all():
        raise ValueError("Finite scalar summaries and a nonempty request vector required")
    delta = mean - c.mean()
    if mae < abs(delta) - 1e-10:
        raise ValueError("Inconsistent mean and error")
    jensen = abs(c - mean).mean() - mae
    # At equality the two clipping thresholds can cross outside the observed support.
    if jensen <= 1e-12 * max(1, abs(mean), mae):
        return jensen, jensen
    lo = lower_threshold(c, max(0, (mae + delta) / 2))
    hi = -lower_threshold(-c, max(0, (mae - delta) / 2))
    clipped = np.clip(c, lo, hi)
    # Sum all absolute deviations from a sorted vector without a quadratic matrix.
    ordered = np.sort(c)
    prefix = np.r_[0.0, np.cumsum(ordered)]
    k = np.searchsorted(ordered, clipped)
    total = (2 * k - len(c)) * clipped + prefix[-1] - 2 * prefix[k]
    return jensen, total.mean() / len(c) - mae


def analyze(frontier: Path, root: Path = ROOT) -> pd.DataFrame:
    data = json.loads(frontier.read_text())
    if data["meta"]["cond_mode"] != "real":
        raise ValueError("Expected a held-out request evaluation")
    pairs = request_pairs(data["meta"]["condition_indices"], root)
    rows = []
    for row in data["runs"]:
        for scorer, prefix in [("v1", ""), ("v0", "secondary_")]:
            record = dict(
                method=row["method"],
                nfe=row["nfe"],
                draw=row["seed"],
                scorer=scorer,
                joint_gain=row[prefix + "pairing_gain"],
            )
            for c, axis in zip(pairs.T, ["dev", "hk"]):
                jensen, floor = gain_floor(c, row[prefix + axis + "_mean"], row[prefix + axis + "_mae"])
                record[axis + "_jensen"] = jensen
                record[axis + "_floor"] = floor
            for axis, other in [("dev", "hk"), ("hk", "dev")]:
                record[axis + "_ceiling"] = 2 * record["joint_gain"] - record[other + "_floor"]
                if record[axis + "_floor"] > record[axis + "_ceiling"] + 1e-5:
                    raise ValueError("Bounds inconsistent with observed aggregate gain")
            rows.append(record)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontier", type=Path, default=ROOT / "runs/paper_seed69_w2/frontier_real.json")
    parser.add_argument("--out", type=Path, default=ROOT / "research/bounds_seed69.csv")
    args = parser.parse_args()
    df = analyze(args.frontier)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    group = df.groupby(["scorer", "method", "nfe"])
    avg = group[["joint_gain", "dev_floor", "hk_floor"]].mean()
    print("Settings with both draw-averaged coordinate lower bounds above 1e-5")
    print(avg.loc[avg[["dev_floor", "hk_floor"]].min(axis=1) > 1e-5].to_string())


if __name__ == "__main__":
    main()
