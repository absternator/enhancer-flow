
import numpy as np
from enhancer_flow.eval.motifs import (
    has_motif,
    make_toy_pwm,
    motif_cooccurrence,
    motif_enrichment,
    motif_frequencies,
    motif_spacing,
    reverse_complement_pssm,
    scan_sequence,
)

def test_pwm_max_score_and_pssm_shape():
    pwm = make_toy_pwm("GATA", "GATAAG")
    assert pwm.width == 6
    assert pwm.pssm().shape == (6, 4)
    # max score is achieved by the consensus, should exceed the min
    assert pwm.max_score() > pwm.min_score()


def test_planted_consensus_is_found():
    pwm = make_toy_pwm("TATA", "TATAAA", strength=0.9)
    seq = "GGGGG" + "TATAAA" + "GGGGG"  # consensus planted at position 5
    hits = scan_sequence(seq, pwm, rel_threshold=0.8, both_strands=False)
    positions = [pos for pos, strand, score in hits]
    assert 5 in positions


def test_reverse_complement_strand_detected():
    pwm = make_toy_pwm("M", "AAATTT", strength=0.9)
    # reverse complement of AAATTT is AAATTT (palindrome-ish) -> use a clear one
    pwm2 = make_toy_pwm("M2", "ACGTGG", strength=0.9)
    # plant the reverse complement (CCACGT) so only the - strand should hit
    rc = "CCACGT"
    seq = "TTTTT" + rc + "TTTTT"
    hits = scan_sequence(seq, pwm2, rel_threshold=0.8, both_strands=True)
    strands = {strand for _, strand, _ in hits}
    assert "-" in strands


def test_absent_motif_not_found():
    pwm = make_toy_pwm("X", "GGGGGGGG", strength=0.95)
    seq = "ACACACACACACACACACAC"  # no G at all
    assert not has_motif(seq, pwm, rel_threshold=0.85)


def test_reverse_complement_pssm_involution():
    pwm = make_toy_pwm("Z", "ACGTA")
    p = pwm.pssm()
    # applying RC twice returns the original PSSM
    assert np.allclose(reverse_complement_pssm(reverse_complement_pssm(p)), p)


def test_frequencies_and_enrichment_direction():
    pwm = make_toy_pwm("E", "GAATTC", strength=0.9)
    # generated set: half contain the motif; real set: all contain it
    gen = ["GAATTC" + "A" * 20, "C" * 26, "GAATTC" + "T" * 20, "G" * 26]
    real = ["GAATTC" + "A" * 20] * 4
    freqs_gen = motif_frequencies(gen, [pwm], rel_threshold=0.8)
    assert 0.0 < freqs_gen["E"] < 1.0
    enr = motif_enrichment(gen, real, [pwm], rel_threshold=0.8)
    # generated under-produces the motif vs real -> negative log2 ratio
    assert enr["E"]["real_freq"] >= enr["E"]["gen_freq"]
    assert enr["E"]["log2_ratio"] <= 0.0


def test_cooccurrence_and_spacing_run():
    a = make_toy_pwm("A", "GAATTC", strength=0.9)
    b = make_toy_pwm("B", "TTTAAA", strength=0.9)
    seqs = ["GAATTC" + "G" * 10 + "TTTAAA", "C" * 30, "GAATTC" + "TTTAAA"]
    co = motif_cooccurrence(seqs, [a, b], rel_threshold=0.8)
    assert co.shape == (2, 2)
    assert co[0, 0] >= co[0, 1]  # self-presence >= co-presence
    sp = motif_spacing(seqs, a, b, rel_threshold=0.8)
    assert sp.ndim == 1 and (sp >= 0).all()
