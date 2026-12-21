

from __future__ import annotations
import subprocess
from dataclasses import dataclass
import numpy as np
from pathlib import Path
from ..data.encoding import ALPHABET, _CHAR_TO_IDX, _COMPLEMENT_ORDER

UNIFORM_BG = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)

@dataclass
class PWM:
    """A position-weight matrix for one TF motif.

    Attributes:
        name: motif/TF identifier (e.g. a JASPAR id or TF symbol).
        matrix: ``(W, 4)`` array of probabilities; each row (position) sums to 1,
            columns ordered A, C, G, T. ``W`` is the motif width.
    """
    name: str
    matrix: np.ndarray

    @property
    def width(self) -> int:
        return self.matrix.shape[0]

    def pssm(self, background: np.ndarray = UNIFORM_BG, pseudocount: float = 0.01) -> np.ndarray:
        """Convert probabilities to a log2 log-odds scoring matrix ``(W, 4)``.

        ``score(base) = log2( (p + pc) / (bg + pc) )``. Pseudocounts keep the log
        finite where a base has zero observed probability. The PSSM is what we
        slide across sequences; a window's score is the sum of per-position
        log-odds for the bases it contains.
        """
        p = self.matrix + pseudocount
        p /= p.sum(axis=1, keepdims=True)
        return np.log2(p / ((background + pseudocount) / (background + pseudocount).sum()))

    def max_score(self, **kw) -> float:
        """Best achievable log-odds score (sum of per-position column maxima).

        Used to set a relative threshold (e.g. 0.8 * max_score) for calling hits.
        """
        return float(self.pssm(**kw).max(axis=1).sum())

    def min_score(self, **kw) -> float:
        """Worst achievable log-odds score (sum of per-position column minima)."""
        return float(self.pssm(**kw).min(axis=1).sum())

# ---------------------------------------------------------------------------
# Motif sources
# ---------------------------------------------------------------------------
def make_toy_pwm(name: str, consensus: str, strength: float = 0.8) -> PWM:
    """Build a PWM that prefers a given consensus string (for tests/demos).

    Each consensus position gets probability ``strength`` on its base and the
    remainder spread over the other three. A sequence containing the consensus
    will score near the motif's max.
    """
    w = len(consensus)
    matrix = np.full((w, 4), (1.0 - strength) / 3.0)
    for i, c in enumerate(consensus.upper()):
        matrix[i, _CHAR_TO_IDX[c]] = strength
    return PWM(name=name, matrix=matrix)


def load_jaspar_motifs(tax_group: str = "insects", collection: str = "CORE", limit: int | None = None) -> list[PWM]:
    """Load real PWMs from JASPAR via the optional ``pyjaspar`` dependency.

    For DeepSTARR (Drosophila) use ``tax_group="insects"``. Returns a list of
    ``PWM`` objects. Raises a helpful error if ``pyjaspar`` is not installed.
    """
    try:
        from pyjaspar import jaspardb
    except ImportError as e:  # pragma: no cover - exercised only without the dep
        raise ImportError(
            "load_jaspar_motifs needs the optional 'motif' extra: "
            "pip install -e '.[motif]'  (installs pyjaspar)"
        ) from e

    jdb  = jaspardb()
    motifs = jdb.fetch_motifs(collection=collection, tax_group=tax_group)
    out: list[PWM] = []

    for m in motifs[: limit or len(motifs)]:
        pwm = m.counts.normalize(pseudocounts=0.0)
        matrix = np.stack([pwm[c] for c in ALPHABET], axis=1) # W, 4
        out.append(PWM(name=m.matrix_id + "_" + (m.name or ""), matrix=matrix))

    return out


load_jasper_motifs = load_jaspar_motifs  # original spelling


# ---------------------------------------------------------------------------
# Core scanning
# ---------------------------------------------------------------------------
def _seq_to_idx(seq: str) -> np.ndarray:
    return np.fromiter((_CHAR_TO_IDX.get(c.upper(), -1) for c in seq),
                       dtype=np.int64, count=len(seq))


def reverse_complement_pssm(pssm: np.ndarray) -> np.ndarray:
    """PSSM that scores the reverse-complement strand: flip positions + complement
    columns. Lets us scan both strands without copying every sequence."""
    return pssm[::-1][:, _COMPLEMENT_ORDER]


def scan_sequence(
    seq: str, pwm: PWM, *, rel_threshold: float = 0.8, both_strands: bool = True,
    background: np.ndarray = UNIFORM_BG,
) -> list[tuple[int, str, float]]:
    """Find motif hits in one sequence.

    Slides the PSSM across every window; a window scoring above
    ``rel_threshold * max_score`` is a hit. Scans the reverse strand too unless
    disabled. Returns a list of ``(position, strand, score)`` for each hit, where
    ``strand`` is "+" or "-".

    The relative-threshold heuristic (fraction of the max possible score) is a
    standard, dependency-free way to call hits; FIMO's p-value threshold is more
    principled but needs the MEME suite (see ``run_fimo``).
    """
    idx = _seq_to_idx(seq)
    w = pwm.width
    n_windows = len(idx) - w + 1
    if n_windows <= 0:
        return []
    fwd = pwm.pssm(background)
    thr = rel_threshold * pwm.max_score(background=background)
    hits: list[tuple[int, str, float]] = []

    def _scan(pssm: np.ndarray, strand: str) -> None:
        scores = np.zeros(n_windows, dtype=np.float64)
        valid = np.ones(n_windows, dtype=bool)
        for offset in range(w):
            bases = idx[offset : offset + n_windows]  # base at this PSSM column
            valid &= bases >= 0  # windows containing N are invalid
            scores += np.where(bases >= 0, pssm[offset, np.clip(bases, 0, 3)], 0.0)
        for j in np.nonzero((scores >= thr) & valid)[0]:
            hits.append((int(j), strand, float(scores[j])))

    _scan(fwd, "+")
    if both_strands:
        _scan(reverse_complement_pssm(fwd), "-")
    return hits


def has_motif(seq: str, pwm: PWM, **kw) -> bool:
    """Whether a sequence contains at least one hit for the motif."""
    return len(scan_sequence(seq, pwm, **kw)) > 0

# ---------------------------------------------------------------------------
# Enrichment + grammar metrics
# ---------------------------------------------------------------------------
def motif_frequencies(seqs: list[str], pwms: list[PWM], **kw) -> dict[str, float]:
    """Fraction of sequences containing each motif (presence rate per motif)."""
    n = max(len(seqs), 1)
    return {
        p.name: sum(1 for s in seqs if has_motif(s, p, **kw)) / n
        for p in pwms
    }


def motif_enrichment(
    gen_seqs: list[str], real_seqs: list[str], pwms: list[PWM], **kw,
) -> dict[str, dict[str, float]]:
    """Compare motif presence between generated and real sequences.

    For each motif returns ``{gen_freq, real_freq, log2_ratio}``. A ``log2_ratio``
    near 0 means the generator recovers that TF program at the real rate;
    strongly negative means it under-produces the motif, positive means it
    over-produces it. This is the headline biological check (plan 9.3): do
    generated enhancers carry the right TF vocabulary at the right rates?
    """
    gen = motif_frequencies(gen_seqs, pwms, **kw)
    real = motif_frequencies(real_seqs, pwms, **kw)
    eps = 1e-6
    out: dict[str, dict[str, float]] = {}
    for p in pwms:
        g, r = gen[p.name], real[p.name]
        out[p.name] = {
            "gen_freq": g,
            "real_freq": r,
            "log2_ratio": float(np.log2((g + eps) / (r + eps))),
        }
    return out


def motif_cooccurrence(seqs: list[str], pwms: list[PWM], **kw) -> np.ndarray:
    """Symmetric ``(M, M)`` matrix: fraction of sequences where motifs i AND j
    both occur. The diagonal is each motif's own presence rate. Captures the
    "which TFs work together" part of enhancer grammar."""
    m = len(pwms)
    present = np.zeros((len(seqs), m), dtype=bool)
    for si, s in enumerate(seqs):
        for pi, p in enumerate(pwms):
            present[si, pi] = has_motif(s, p, **kw)
    n = max(len(seqs), 1)
    return (present.T.astype(np.float64) @ present.astype(np.float64)) / n


def motif_spacing(
    seqs: list[str], pwm_a: PWM, pwm_b: PWM, *, max_distance: int = 200, **kw,
) -> np.ndarray:
    """Distances between the nearest A-hit and B-hit within each sequence.

    Returns a 1-D array of absolute start-position distances (<= ``max_distance``).
    Periodic or constrained spacing between cooperating TFs is a hallmark of real
    regulatory grammar; comparing this distribution between generated and real
    sequences tests whether the generator learned syntax, not just words.
    """
    dists: list[int] = []
    for s in seqs:
        a = [pos for pos, _, _ in scan_sequence(s, pwm_a, **kw)]
        b = [pos for pos, _, _ in scan_sequence(s, pwm_b, **kw)]
        for pa in a:
            near = [abs(pa - pb) for pb in b if abs(pa - pb) <= max_distance]
            if near:
                dists.append(min(near))
    return np.array(dists, dtype=np.int64)


# ---------------------------------------------------------------------------
# Optional FIMO backend (requires the MEME suite, installed outside pip)
# ---------------------------------------------------------------------------
def run_fimo(fasta_path: str | Path, meme_motifs_path: str | Path,
             out_dir: str | Path = "fimo_out", qval_thresh: float = 0.05) -> Path:
    """Run FIMO from the MEME suite on a FASTA against a MEME-format motif file.

    Requires ``fimo`` on PATH (install the MEME suite separately; it is not a pip
    package). Returns the path to FIMO's TSV output for downstream parsing. Use
    this for p-value-calibrated hit calling; the pure-Python scanner above is the
    dependency-free default.
    """
    out = Path(out_dir)
    cmd = ["fimo", "--oc", str(out), "--qv-thresh", "--thresh", str(qval_thresh),
           str(meme_motifs_path), str(fasta_path)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as e:  # pragma: no cover
        raise FileNotFoundError(
            "fimo not found on PATH. Install the MEME suite "
            "(https://meme-suite.org) to use the FIMO backend; the pure-Python "
            "PWM scanner in this module does not require it."
        ) from e
    return out / "fimo.tsv"


def write_fasta(seqs: list[str], path: str | Path, prefix: str = "seq") -> Path:
    """Write sequences to a FASTA file (e.g. to feed ``run_fimo``)."""
    path = Path(path)
    with open(path, "w") as fh:
        for i, s in enumerate(seqs):
            fh.write(f">{prefix}_{i}\n{s}\n")
    return path
