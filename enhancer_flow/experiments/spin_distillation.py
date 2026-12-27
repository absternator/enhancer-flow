"""One-pass distillation of a zero-field Ising chain with observable random bonds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import sparse
from scipy.stats import t

LAGS = (1, 2, 4, 8, 16)
METHODS = ("left", "pooled", "sine", "joint", "combined", "priority")


def probabilities(controls, length):
    """Two bond probabilities, one for each side of the open chain."""
    return controls[:, (np.arange(length - 1) >= length // 2).astype(int)]


def expected_counts(p):
    """Expected number of maximal clusters by size, averaged over requests."""
    length = p.shape[1] + 1
    cuts = np.pad(1 - p, ((0, 0), (1, 1)), constant_values=1)
    inside = np.ones((len(p), length))
    counts = np.zeros(length + 1)
    for n in range(1, length + 1):
        counts[n] = (cuts[:, :-n] * inside * cuts[:, n:]).sum() / len(p)
        inside = inside[:, :-1] * p[:, n - 1 :]
    return counts


def pattern(left, right, radius):
    return np.minimum(left, radius) * (radius + 1) + np.minimum(right, radius)


def geometry(radius):
    offsets = np.arange(-radius, radius + 1)
    left, right = np.divmod(np.arange((radius + 1) ** 2), radius + 1)
    mask = (offsets >= -left[:, None]) & (offsets <= right[:, None])
    return offsets, mask


def statistics(counts, radius):
    """Linear endpoint coefficients and symmetric quadratic adjacency operator."""
    offsets, mask = geometry(radius)
    width = len(offsets)
    target = np.zeros(mask.shape)
    rows, cols, values = [], [], []
    length = len(counts) - 1
    for n in range(1, length + 1):
        i = np.arange(n)
        state = pattern(i, n - 1 - i, radius)
        np.add.at(target, state, counts[n] / (length * np.sqrt(n)))
        # Offset k at i and k-1 at i+1 refer to the same Gaussian spin noise.
        source = state[:-1, None] * width + np.arange(1, width)
        dest = state[1:, None] * width + np.arange(width - 1)
        valid = mask.ravel()[source] & mask.ravel()[dest]
        rows.extend(source[valid])
        cols.extend(dest[valid])
        values.extend(np.full(valid.sum(), counts[n] / (length - 1)))
    matrix = sparse.csr_matrix((values, (rows, cols)), shape=(mask.size, mask.size))
    return target * mask, (matrix + matrix.T) * 0.5


def normalize(w):
    return w / np.linalg.norm(w, axis=1, keepdims=True)


def fit(target, operator, initial, *, tol=1e-8, steps=5000):
    """Block-normalized ascent with a concavity certificate in squared weights."""
    w = initial.copy()
    for step in range(steps + 1):
        gradient = target + 2 * (operator @ w.ravel()).reshape(w.shape)
        dq = np.divide(gradient, 2 * w, out=np.zeros_like(w), where=w > 0)
        gap = (dq.max(axis=1) - (gradient * w).sum(axis=1) / 2).sum()
        if gap <= tol:
            return w, {"steps": step, "gap": float(max(0, gap))}
        # Half damping avoids a two-cycle for the adjacency-only objective.
        norm = np.linalg.norm(gradient, axis=1, keepdims=True)
        unit = np.divide(gradient, norm, out=w.copy(), where=norm > 0)
        w = normalize(w + unit)
    raise RuntimeError(f"Optimization gap {gap} exceeds {tol}")


def students(counts, radius, strength):
    offsets, mask = geometry(radius)
    # If the left teacher's source is invisible, all accessible noises tie.
    left = np.eye(len(offsets))[mask.argmax(axis=1)]
    pooled = normalize(mask.astype(float))
    sine = normalize(mask * np.cos(np.pi * offsets / (2 * radius + 2)))
    target, operator = statistics(counts, radius)
    joint, cert1 = fit(np.zeros_like(target), operator, pooled)
    combined, cert2 = fit(target, strength * operator, pooled)
    return dict(zip(METHODS, (left, pooled, sine, joint, combined, mask), strict=True)), dict(
        joint=cert1, combined=cert2
    )


def sample(bonds, noise, w):
    """Vectorized local decoder. No spin depends on another decoded spin."""
    r = w.shape[1] // 2
    edges = sliding_window_view(np.pad(bonds, ((0, 0), (r, r))), 2 * r, axis=1)
    left = np.cumprod(edges[..., :r][..., ::-1], axis=-1).sum(axis=-1)
    right = np.cumprod(edges[..., r:], axis=-1).sum(axis=-1)
    windows = sliding_window_view(np.pad(noise, ((0, 0), (r, r))), 2 * r + 1, axis=1)
    local = w[pattern(left, right, r)]
    if w.dtype == bool:
        # Gaussian magnitudes give iid continuous priorities independent of the signs.
        index = np.argmax(np.where(local, np.abs(windows), -1), axis=-1)
        return np.take_along_axis(windows, index[..., None], axis=-1)[..., 0] >= 0
    logits = np.einsum("ijk,ijk->ij", local, windows)
    return logits >= 0


def exact_sample(bonds, noise):
    """Independent fair sign at each cluster's left endpoint."""
    start = np.pad(~bonds, ((0, 0), (1, 0)), constant_values=True)
    indices = np.maximum.accumulate(start * np.arange(noise.shape[1]), axis=1)
    return np.take_along_axis(noise, indices, axis=1) >= 0


def errors(counts, w, lags=LAGS, *, teacher="pooled"):
    """Exact correlation deficits and disagreement with the corresponding teacher."""
    r = w.shape[1] // 2
    length = len(counts) - 1
    totals = np.zeros(len(lags) + 1)
    for n in range(1, length + 1):
        i = np.arange(n)
        local = w[pattern(i, n - 1 - i, r)]
        if w.dtype == bool:
            lo, hi = np.maximum(0, i - r), np.minimum(n, i + r + 1)
            for j, d in enumerate(lags):
                intersection = np.maximum(0, hi[:-d] - lo[d:])
                union = hi[d:] - lo[:-d]  # Exact for overlapping windows. Disjoint pairs contribute zero.
                totals[j] += counts[n] * (1 - intersection / union).sum() / (length - d)
            totals[-1] += counts[n] * (1 - (hi - lo) / n).sum() / (2 * length)
            continue
        for j, d in enumerate(lags):
            if d > 2 * r:
                rho = np.zeros(max(n - d, 0))
            else:
                rho = np.sum(local[:-d, d:] * local[d:, :-d], axis=1)
            totals[j] += counts[n] * 2 * np.arccos(rho.clip(0, 1)).sum() / (np.pi * (length - d))
        if teacher == "left":
            rho = np.where(i <= r, local[i, np.maximum(0, r - i)], 0.0)
        else:
            rho = local.sum(axis=1) / np.sqrt(n)
        totals[-1] += counts[n] * np.arccos(rho.clip(0, 1)).sum() / (np.pi * length)
    return dict(zip([f"lag_{d}" for d in lags] + ["coupled_error"], totals.tolist(), strict=True))


def paired_mmd(x, y):
    """Unbiased per-request MMD². Only different draw indices are independent."""
    draws = x.shape[1]
    spins = 2.0 * np.concatenate((x, y), axis=1) - 1.0
    # exp(-4 * fractional Hamming distance) is a product kernel.
    gram = np.exp(2 * (spins @ spins.transpose(0, 2, 1) / spins.shape[-1] - 1))
    differences = gram[:, :draws] - gram[:, draws:]
    paired = differences[:, :, :draws] - differences[:, :, draws:]
    return (paired.sum(axis=(1, 2)) - np.trace(paired, axis1=1, axis2=2)) / (draws * (draws - 1))


def mmd(controls, length, models, rng, draws):
    """Use the same bonds and Gaussian noise for every method and the reference."""
    scores = {name: [] for name in models}
    for start in range(0, len(controls), 16):
        batch = controls[start : start + 16]
        p = probabilities(np.repeat(batch, draws, axis=0), length)
        bonds = rng.random(p.shape) < p
        noise = rng.normal(size=(len(p), length))
        ref = exact_sample(bonds, noise).reshape(len(batch), draws, length)
        for name, w in models.items():
            x = sample(bonds, noise, w).reshape(ref.shape)
            scores[name].extend(paired_mmd(x, ref).tolist())
    return scores


def trial(rep, length, radius, strength, requests, draws):
    rng = np.random.default_rng(103001 + rep)
    train = rng.uniform(0.2, 0.95, (256, 2))
    counts = expected_counts(probabilities(train, length))
    models, certificates = students(counts, radius, strength)
    results = {}
    for split, bounds in (("matched", (0.2, 0.95)), ("stress", (0.95, 0.995))):
        test = rng.uniform(*bounds, (requests, 2))
        counts = expected_counts(probabilities(test, length))
        scores = mmd(test, length, models, rng, draws)
        results[split] = {}
        for name, w in models.items():
            row = errors(counts, w, teacher=name if name in ("left", "priority") else "pooled")
            row["mean_deficit"] = float(np.mean([row[f"lag_{d}"] for d in LAGS]))
            row["mmd2"] = float(np.mean(scores[name]))
            results[split][name] = row
    return {"rep": rep, "certificates": certificates, "results": results}


def summarize(trials):
    for split in ("matched", "stress"):
        print(f"\n{split}  paired differences use priority minus comparator (lower is better)")
        for name in METHODS:
            fields = [f"{name:10s}"]
            for metric in ("mean_deficit", "mmd2"):
                data = [trial["results"][split] for trial in trials]
                vals = np.array([d[name][metric] for d in data])
                diff = np.array([d["priority"][metric] for d in data]) - vals
                fields.append(f"{metric}={vals.mean():.6f}")
                if len(vals) > 1 and name != "priority":
                    half = t.ppf(0.975, len(vals) - 1) * diff.std(ddof=1) / np.sqrt(len(vals))
                    fields.append(f"delta={diff.mean():+.6f} [{diff.mean() - half:+.6f},{diff.mean() + half:+.6f}]")
            print("  ".join(fields))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius", type=int, default=4)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--strength", type=float, default=2.0)
    parser.add_argument("--requests", type=int, default=256)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (
        args.start >= 0
        and 1 <= args.radius < args.length
        and args.length > max(LAGS)
        and min(args.reps, args.requests) > 0
        and args.draws >= 2
        and np.isfinite(args.strength)
        and args.strength >= 0
    ):
        parser.error(
            "Require 1 <= radius < length, length > 16, positive counts, draws >= 2 and finite nonnegative strength"
        )
    config = vars(args).copy()
    path = config.pop("out")
    reps = config.pop("reps")
    start = config.pop("start")
    trials = [trial(rep, **config) for rep in range(start, start + reps)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(config=config, trials=trials), indent=2, allow_nan=False) + "\n")
    summarize(trials)


if __name__ == "__main__":
    main()
