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

    return float(diff @ diff + np.trace(cov_gen + cov_real - 2 * cov_mean))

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