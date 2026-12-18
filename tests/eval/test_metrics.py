import numpy as np
import pytest

from enhancer_flow.data import ALPHABET
from enhancer_flow.eval.metrics import (
    EvalReport,
    jensen_shannon,
    kmer_js,
    kmer_spectrum,
)


# --- kmer_spectrum ---------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 3])
def test_spectrum_shape_and_normalized(k):
    spec = kmer_spectrum(["ACGTACGTAC", "TTGGCCAATG"], k)
    assert spec.shape == (4 ** k,)
    assert spec.min() >= 0.0
    assert np.isclose(spec.sum(), 1.0)


def test_spectrum_counts_known_kmers():
    # "ACGT" contains AC, CG, GT once each -> 1/3 mass on each, 0 elsewhere.
    spec = kmer_spectrum(["ACGT"], 2)
    index = {a + b: 4 * ALPHABET.index(a) + ALPHABET.index(b) for a in ALPHABET for b in ALPHABET}
    for kmer in ("AC", "CG", "GT"):
        assert np.isclose(spec[index[kmer]], 1 / 3)
    assert np.isclose(spec.sum(), 1.0)
    assert np.count_nonzero(spec) == 3


def test_spectrum_pools_across_sequences():
    pooled = kmer_spectrum(["AAAA", "CCCC"], 2)
    aa = kmer_spectrum(["AAAA"], 2)
    cc = kmer_spectrum(["CCCC"], 2)
    assert np.allclose(pooled, 0.5 * (aa + cc))  # equal windows per sequence



# --- jensen_shannon --------------------------------------------------------

def test_js_identical_is_zero():
    p = np.array([0.1, 0.2, 0.3, 0.4])
    assert np.isclose(jensen_shannon(p, p.copy()), 0.0)


def test_js_disjoint_support_is_one():
    # Base-2 JS is bounded by 1, attained when the supports do not overlap.
    p = np.array([0.5, 0.5, 0.0, 0.0])
    q = np.array([0.0, 0.0, 0.5, 0.5])
    assert np.isclose(jensen_shannon(p, q), 1.0)


def test_js_is_symmetric_and_bounded():
    rng = np.random.default_rng(0)
    for _ in range(5):
        p = rng.dirichlet(np.ones(16))
        q = rng.dirichlet(np.ones(16))
        d = jensen_shannon(p, q)
        assert np.isclose(d, jensen_shannon(q, p))
        assert 0.0 <= d <= 1.0


def test_js_normalizes_its_inputs():
    p = np.array([1.0, 3.0])
    q = np.array([2.0, 2.0])
    assert np.isclose(jensen_shannon(p, q), jensen_shannon(p / p.sum(), q * 10))


def test_js_zero_bin_in_p_does_not_break():
    # a > 0 mask keeps 0 * log(0) terms out of the sum.
    d = jensen_shannon(np.array([0.0, 1.0]), np.array([0.5, 0.5]))
    assert np.isfinite(d)
    assert d > 0.0


# --- kmer_js ---------------------------------------------------------------

def test_kmer_js_keys_match_requested_ks():
    seqs = ["ACGTACGTACGT", "TTGGCCAATTGG"]
    out = kmer_js(seqs, seqs, ks=(2, 4))
    assert set(out) == {2, 4}


def test_kmer_js_identical_sets_are_zero():
    seqs = ["ACGTACGTACGTAC", "TTGGCCAATTGGCC"]
    out = kmer_js(seqs, list(seqs))
    assert set(out) == {3, 4, 5, 6}
    assert all(np.isclose(v, 0.0) for v in out.values())


def test_kmer_js_different_sets_are_positive():
    gen = ["A" * 50]
    real = ["C" * 50]
    out = kmer_js(gen, real, ks=(3,))
    assert np.isclose(out[3], 1.0)  # poly-A vs poly-C share no k-mers


def test_kmer_js_ranks_similar_above_dissimilar():
    rng = np.random.default_rng(0)

    def sample(weights, n=200, length=100):
        p = np.array(weights, dtype=float)
        p /= p.sum()
        idx = rng.choice(4, size=(n, length), p=p)
        return ["".join(ALPHABET[i] for i in row) for row in idx]

    real = sample([1, 1, 1, 1])
    similar = sample([1, 1, 1, 1])
    skewed = sample([7, 1, 1, 1])

    out_similar = kmer_js(similar, real, ks=(3,))[3]
    out_skewed = kmer_js(skewed, real, ks=(3,))[3]
    assert out_similar < out_skewed


# --- EvalReport ------------------------------------------------------------


