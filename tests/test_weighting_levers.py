"""Defaults of two optional weighting levers: the pair-mass taper and the hump boost.

Both are flag-gated. With their knobs left at the defaults, a pair's weights are the plain hard
clip (the excess over 1 rescaled to at most B_max) and the boosts are the monotone ramp. These
tests reimplement the hard clip inline and compare against it, so an edit that changes the
default behaviour fails loudly.
"""
import numpy as np
import pytest

from gpae.utils.utils import _compute_pair_gene_weights, compute_pair_boosts


def _hard_clip(w_pg, B_max):
    """The hard clip: rescale the excess weight over 1 so that it sums to at most B_max."""
    excess = w_pg - 1.0
    total_excess = float(excess.sum())
    if B_max is not None and total_excess > B_max and total_excess > 0:
        w_pg = 1.0 + excess * (B_max / total_excess)
        total_excess = B_max
    return w_pg, total_excess


def _hill(pvals, alpha, W_max, n_hill):
    G = max(len(pvals), 1)
    K_p = -np.log10(max(alpha / G, 1e-300))
    s = -np.log10(np.clip(pvals.astype(np.float64), 1e-300, 1.0))
    return 1.0 + (W_max - 1.0) * s ** n_hill / (K_p ** n_hill + s ** n_hill)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_defaults_reproduce_the_hard_clip(seed):
    rng = np.random.default_rng(seed)
    n = 500
    pvals = 10.0 ** (-rng.uniform(0.0, 12.0, size=n))
    genes = np.array([f"g{i}" for i in range(n)], dtype=object)
    gene_to_idx = {str(g): i for i, g in enumerate(genes)}
    alpha, W_max, n_hill, B_max = 5.6689e-4, 1000.0, 8.0, 14985.0

    expected, _ = _hard_clip(_hill(pvals, alpha, W_max, n_hill), B_max)

    got = _compute_pair_gene_weights(
        "ct", "p", genes, pvals, gene_to_idx,
        alpha, W_max, n_hill, B_max, False,
    )
    # rtol is float32-scale: this reference is an independent reimplementation,
    # so it can differ by an ULP from the in-module arithmetic.  The strict
    # bit-for-bit gate is test_knee_equals_bmax_and_gamma_zero_is_the_clip,
    # which compares the module against itself.
    np.testing.assert_allclose(got["pair_weights"], expected.astype(np.float32),
                               rtol=1e-6, atol=0.0)


def test_knee_equals_bmax_and_gamma_zero_is_the_clip():
    """The taper is a strict generalisation: (knee=B_max, gamma=0) == the clip."""
    rng = np.random.default_rng(7)
    pvals = 10.0 ** (-rng.uniform(0.0, 14.0, size=300))
    genes = np.array([f"g{i}" for i in range(300)], dtype=object)
    gene_to_idx = {str(g): i for i, g in enumerate(genes)}
    kw = dict(alpha=5.6689e-4, W_max=1000.0, n_hill=8.0, B_max=14985.0)
    base = _compute_pair_gene_weights("ct", "p", genes, pvals, gene_to_idx,
                                      kw["alpha"], kw["W_max"], kw["n_hill"],
                                      kw["B_max"], False)
    explicit = _compute_pair_gene_weights("ct", "p", genes, pvals, gene_to_idx,
                                          kw["alpha"], kw["W_max"], kw["n_hill"],
                                          kw["B_max"], False,
                                          pair_mass_knee=kw["B_max"], pair_mass_gamma=0.0)
    np.testing.assert_array_equal(base["pair_weights"], explicit["pair_weights"])


def test_taper_only_ever_scales_down():
    """A pair at or below the knee is untouched; above it, mass strictly shrinks."""
    rng = np.random.default_rng(3)
    genes = np.array([f"g{i}" for i in range(400)], dtype=object)
    gene_to_idx = {str(g): i for i, g in enumerate(genes)}
    for hi in (2.0, 6.0, 14.0):          # weak / mid / strong pairs
        pvals = 10.0 ** (-rng.uniform(0.0, hi, size=400))
        plain = _compute_pair_gene_weights("ct", "p", genes, pvals, gene_to_idx,
                                           5.6689e-4, 1000.0, 8.0, 14985.0, False)
        tapered = _compute_pair_gene_weights("ct", "p", genes, pvals, gene_to_idx,
                                             5.6689e-4, 1000.0, 8.0, 14985.0, False,
                                             pair_mass_knee=1000.0, pair_mass_gamma=0.3)
        assert tapered["total_excess"] <= plain["total_excess"] + 1e-6
        assert np.all(tapered["pair_weights"] <= plain["pair_weights"] + 1e-5)


def test_boost_profile_default_is_the_monotone_ramp():
    excess = {f"p{i}": float(i + 1) for i in range(10)}
    weights = {k: np.array([1.0, 2.0, 50.0]) for k in excess}
    got = compute_pair_boosts(excess, weights)
    ranks = np.argsort(np.argsort([got[f"p{i}"] for i in range(10)]))
    # monotone in the input ordering, spanning exactly [1, 5]
    assert min(got.values()) == pytest.approx(1.0)
    assert max(got.values()) == pytest.approx(5.0)
    assert list(ranks) == sorted(ranks)


def test_hump_profile_demotes_the_strongest_pairs():
    excess = {f"p{i}": float(i + 1) for i in range(50)}
    weights = {k: np.array([1.0, 2.0, 50.0]) for k in excess}
    mono = compute_pair_boosts(excess, weights)
    hump = compute_pair_boosts(excess, weights, boost_profile="hump",
                               hump_center=0.8, hump_width=0.15)
    strongest = "p49"
    assert mono[strongest] == pytest.approx(5.0)
    assert hump[strongest] < mono[strongest]          # the top pair is not at the maximum
    assert max(hump.values()) == pytest.approx(5.0, abs=0.05)   # peak sits inside


def test_unknown_profile_raises():
    with pytest.raises(ValueError):
        compute_pair_boosts({"a": 1.0}, {"a": np.array([2.0])}, boost_profile="nope")
