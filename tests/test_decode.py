"""`decode` must invert `encode`, and must be usable on an edited embedding.

The point of a public decode is the second half: a user runs a trajectory model, or
interpolates, or shifts one dimension, and then asks the trained decoder what expression
that corresponds to. For that to be usable at all, decoding has to be deterministic --
otherwise a decoded edit cannot be compared against a decoded baseline, because the two
differ by sampling noise anyway.

That is why `zero_gate` defaults to "expected". The hurdle's zero gate is a Bernoulli, and
`_reconstruct_from_hurdle_quantiles` samples it whatever `recon_strategy` says, so decoding
through that function is stochastic even at recon_strategy="median".
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gpae.models.ae import AutoEncoder


def _ae(lib_cond=False, n_genes=40, latent=8):
    torch.manual_seed(0)
    return AutoEncoder(
        input_dim=n_genes, latent_dim=latent, hidden_units=[32, 32],
        quantiles=[0.01, 0.25, 0.5, 0.75, 0.99], recon_strategy="median",
        beta=0.01, dropout=0.0, lib_size_conditioning=lib_cond,
    ).eval()


def test_decode_is_deterministic_by_default():
    m = _ae()
    z = torch.randn(16, 8)
    assert torch.allclose(m.decode(z), m.decode(z)), (
        "the default must be reproducible, or a decoded edit cannot be compared "
        "against a decoded baseline")


def test_sampling_the_zero_gate_is_opt_in_and_does_vary():
    m = _ae()
    z = torch.randn(16, 8)
    torch.manual_seed(1); a = m.decode(z, zero_gate="sample")
    torch.manual_seed(2); b = m.decode(z, zero_gate="sample")
    assert not torch.allclose(a, b), "zero_gate='sample' should draw the gate"


def test_decode_shape_and_response_to_the_latent():
    m = _ae(n_genes=40, latent=8)
    z = torch.randn(12, 8)
    x = m.decode(z)
    assert x.shape == (12, 40)
    # a different latent must give different expression, or the decoder ignores z
    assert not torch.allclose(x, m.decode(torch.randn(12, 8)))


def test_an_edit_to_one_row_leaves_the_others_alone():
    """The property that makes decoding an edited embedding meaningful."""
    m = _ae()
    z = torch.randn(20, 8)
    base = m.decode(z)
    z2 = z.clone()
    z2[5] += 3.0
    edited = m.decode(z2)
    mask = torch.ones(20, dtype=bool); mask[5] = False
    assert torch.allclose(base[mask], edited[mask])
    assert not torch.allclose(base[5], edited[5])


def test_interpolating_in_latent_space_moves_expression_monotonically():
    """Walking z from A to B should walk the decoded profile from A to B too."""
    m = _ae()
    a, b = torch.randn(1, 8), torch.randn(1, 8)
    xa, xb = m.decode(a), m.decode(b)
    dists = []
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = m.decode((1 - w) * a + w * b)
        dists.append(float(torch.norm(x - xb)))
    assert dists == sorted(dists, reverse=True), (
        f"distance to the endpoint should fall monotonically, got {dists}")


def test_lib_conditioned_model_refuses_to_guess_the_library():
    """Silently defaulting log_lib would shift the decoder input without telling anyone."""
    m = _ae(lib_cond=True)
    z = torch.randn(4, 8)
    with pytest.raises(ValueError, match="lib_size_conditioning"):
        m.decode(z)
    assert m.decode(z, log_lib=torch.zeros(4)).shape == (4, 40)


def test_every_backbone_exposes_an_encode_decode_pair():
    from gpae.models.mse_ae import MSEAutoEncoder
    from gpae.models.nb_vae import NBVAE
    for cls in (AutoEncoder, MSEAutoEncoder, NBVAE):
        assert callable(getattr(cls, "encode", None)), cls.__name__
        assert callable(getattr(cls, "decode", None)), cls.__name__


def test_the_backbones_do_not_share_a_decode_signature():
    """The backbones' decode signatures differ, as the README's table of them says.

    The library term differs in KIND between them -- the hurdle takes a standardised
    log-library, NB-VAE a natural-scale total count -- so they cannot be aliased. A shared
    signature in the docs would make a documented call raise TypeError on NB-VAE; pinning the
    difference keeps the docs and the code from drifting apart.
    """
    import inspect

    from gpae.models.mse_ae import MSEAutoEncoder
    from gpae.models.nb_vae import NBVAE

    params = {cls.__name__: set(inspect.signature(cls.decode).parameters) - {"self"}
              for cls in (AutoEncoder, MSEAutoEncoder, NBVAE)}
    assert params["AutoEncoder"] == {"z", "log_lib", "recon_strategy", "zero_gate"}
    assert params["NBVAE"] == {"z", "library", "sample", "lognorm", "target_sum"}
    assert params["MSEAutoEncoder"] == {"z"}
    # The two library arguments are distinct names, not aliases -- so a caller cannot pass
    # one where the other is expected and quietly get a differently-scaled decoder input.
    assert "log_lib" not in params["NBVAE"]
    assert "library" not in params["AutoEncoder"]
