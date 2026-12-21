from dataclasses import dataclass

import numpy as np

from enhancer_flow.data.encoding import ALPHABET

@dataclass(frozen=True)
class EvalReport:
    fbd: float | None = None
    kmer_js: dict[int, float] | None = None
    gc_mean_js: float | None = None
    gc_mean_real: float | None = None
    on_target_mae: float | None = None
    specificity: float | None = None
    max_train_identity: float | None = None
    mean_pairwise_entropy: float | None = None
    notes: str = ""

def kmer_spectrum(seqs: list[str], k: int) -> np.ndarray:
    """Normalized k-mer frequency vector over the 4^k possible k-mers.
    """
    from itertools import product
    kmers = ["".join(p) for p in product(ALPHABET, repeat=k)]
    index = {kmer: idx for idx, kmer in enumerate(kmers)}
    counts = np.zeros(len(kmers), dtype=np.float64)
    for seq in seqs:
        seq = seq.upper()
        for i in range(len(seq) - k + 1):
            kmer = seq[i: i + k]
            if kmer in index:
                counts[index[kmer]] += 1
    total = counts.sum()
    return counts / total if total > 0 else counts


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    """JS divergence between two distributions (base-2, in [0,1])."""
    if p.sum() <= 0 or q.sum() <= 0:
        raise ValueError("Both spectra must have nonzero mass")
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def _kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)

def kmer_js(gen_seqs: list[str], real_seqs: list[str], ks=(3, 4, 5, 6)) -> dict[int, float]:
    """JS divergence of k-mer spectra for several k. Ready to use on real data."""
    return {
        k: jensen_shannon(kmer_spectrum(gen_seqs, k), kmer_spectrum(real_seqs, k))
        for k in ks
    }


def fbd(gen_embeddings: np.ndarray, real_embeddings: np.ndarray) -> float:
    """Frechet distance between two Gaussians fit to embedding sets."""
    from scipy.linalg import sqrtm
    if min(len(gen_embeddings), len(real_embeddings)) < 2:
        raise ValueError("FBD requires at least two samples per distribution")
    mu_gen, mu_real = gen_embeddings.mean(0), real_embeddings.mean(0)
    diff = mu_gen - mu_real
    cov_gen, cov_real = np.cov(gen_embeddings, rowvar=False), np.cov(real_embeddings, rowvar=False)
    # small diagonal jitter keeps the matrix sqrt well-defined when the sample
    # covariance is low-rank (few samples / correlated embedding dims).
    eps = 1e-6
    cov_gen += eps * np.eye(cov_gen.shape[0])
    cov_real += eps * np.eye(cov_real.shape[0])
    cov_mean = sqrtm(cov_gen @ cov_real)
    if np.iscomplexobj(cov_mean):
        cov_mean = cov_mean.real

    return max(float(diff @ diff + np.trace(cov_gen + cov_real - 2 * cov_mean)), 0.0)

def on_target_score(pred_activity: np.ndarray, target_activity: np.ndarray) -> float:
    """Mean absolute error between oracle-predicted and requested (dev,hk)."""
    return float(np.mean(np.abs(pred_activity - target_activity)))

def motif_enrichment(gen_seqs: list[str], real_seqs: list[str], pwms=None, **kw) -> dict:
    """
    Pass ``pwms`` as a list of ``eval.motifs.PWM`` (load real ones with
    ``eval.motifs.load_jaspar_motifs`` or build toy ones with ``make_toy_pwm``).
    Returns per-motif ``{gen_freq, real_freq, log2_ratio}``. See ``eval/motifs.py``
    for the full scanner, co-occurrence, spacing, and the optional FIMO backend.
    """
    from .motifs import motif_enrichment as _impl
    if pwms is None:
        raise ValueError(
            "motif_enrichment now requires `pwms` (a list of eval.motifs.PWM). "
            "Load JASPAR motifs via eval.motifs.load_jaspar_motifs() or build toy "
            "ones via eval.motifs.make_toy_pwm()."
        )
    return _impl(gen_seqs, real_seqs, pwms, **kw)

def nfe_quality_frontier(points: list[tuple[int, float]]) -> list[tuple[int, float]]:
    """Sort/clean (NFE, quality) points for the headline Pareto plot.

    ``quality`` here is whatever single scalar you headline (e.g. -FBD or
    on-target). Returns the Pareto-efficient frontier sorted by NFE.
    """
    # ascending NFE; at equal NFE the BEST quality first so a dominated tie isn't kept
    points = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier: list[tuple[int, float]] = []
    best = -np.inf
    for nfe, quality in points:
        if quality > best:
            frontier.append((nfe, quality))
            best = quality
    return frontier

def control_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    """Per-task diagnostics plus the exact expected MAE after permuting targets."""
    pred, target = np.asarray(pred), np.asarray(target)
    if pred.ndim != 2 or pred.shape[1] != 2 or target.shape not in ((2,), pred.shape):
        raise ValueError("Provide one dev/hk target or one per prediction")
    if not np.isfinite(pred).all() or not np.isfinite(target).all():
        raise ValueError("Non-finite oracle prediction or target")
    err = np.abs(pred - target)
    result = {"on_target_mae": float(err.mean()),
              "specificity": float((pred[:, 0] - pred[:, 1]).mean())}
    for i, name in enumerate(("dev", "hk")):
        result[f"{name}_mae"] = float(err[:, i].mean())
        result[f"{name}_mean"] = float(pred[:, i].mean())
    if target.ndim == 2:
        # Sum |x-y| over all pairs without allocating an N x N matrix.
        null = []
        for x, y in zip(pred.T.astype(float), target.T.astype(float)):
            y = np.sort(y)
            sums = np.r_[0.0, np.cumsum(y)]
            k = np.searchsorted(y, x)
            null.append(((2*k - len(y))*x + sums[-1] - 2*sums[k]).mean() / len(y))
        result["shuffled_mae"] = float(np.mean(null))
        result["pairing_gain"] = result["shuffled_mae"] - result["on_target_mae"]
    return result
