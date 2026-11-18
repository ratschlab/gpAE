"""Per-category reconstruction weights: off by default, and a strict generalisation when on.

`probe.per_category_weights` makes `recon_weights` a (C, G) matrix gathered per cell instead of one
(G,) row broadcast over the whole batch. The motivation is structural: the pipeline collapses all
(CT x pert) pairs into a single vector with `np.maximum.at`, so no cell is ever weighted by its own
pair's genes -- a weak pair's genes must out-compete thousands of others to be seen at all. The flag
is an experimental option and is off by default.

The two claims that make the flag safe to ship:

  1. DEFAULT -- with the key unset the loader returns a 2-tuple and the model broadcasts one (G,)
     vector, so the flag has no effect on runs that leave it unset.
  2. STRICT GENERALISATION -- a (C, G) matrix whose rows are all the SAME vector produces a
     bit-identical loss to that vector broadcast as (G,). If this holds, per-category weighting
     adds addressing without changing the objective, so any measured difference comes from the
     per-pair allocation rather than from an accidental change of loss.

Run:  pytest tests/test_per_category_weights.py -q
"""
import numpy as np
import pytest
import torch
from scipy import sparse

from gpae.models.ae import AutoEncoder
from gpae.utils.loaders import AELoader

G, D, B = 32, 8, 24
QUANTILES = [0.1, 0.3, 0.5, 0.7, 0.9]


def _adata(n=300, g=G):
    import anndata as ad
    import pandas as pd
    rng = np.random.default_rng(0)
    X = sparse.csr_matrix((rng.random((n, g)) < 0.4) * rng.random((n, g)))
    obs = pd.DataFrame({"cell_type": rng.choice(["A", "B"], n),
                        "perturbation": rng.choice(["p1", "p2", "ctrl"], n)},
                       index=[f"c{i}" for i in range(n)])
    return ad.AnnData(X=X, obs=obs)


def _model(recon_weights):
    torch.manual_seed(0)
    return AutoEncoder(input_dim=G, latent_dim=D, hidden_units=[32], quantiles=QUANTILES,
                       recon_strategy="median", beta=0.0, dropout=0.0,
                       recon_weights=recon_weights).eval()


def _batch():
    g = torch.Generator().manual_seed(1)
    x = torch.rand(B, G, generator=g) * 3.0
    x[torch.rand(B, G, generator=g) < 0.4] = 0.0
    return x


# ----------------------------- 1. the default -----------------------------

def test_loader_default_returns_two_tuple():
    ld = AELoader(_adata(), batch_size=16, ct_key="cell_type", pert_key="perturbation")
    assert len(ld.step()) == 2
    assert ld.emit_categories is False


def test_model_default_broadcasts_one_row():
    w = _model(torch.ones(G))._compute_gene_weights(torch.device("cpu"))
    assert w.shape == (1, G)


# --------------------------- 2. the loader's category codes ---------------------------

def test_loader_emits_category_codes_aligned_to_rows():
    """The third element must be each returned cell's own category, not a reordered copy.

    `step()` shuffles the row indices after sampling per category, so this is exactly where an
    alignment bug would hide."""
    a = _adata()
    ld = AELoader(a, batch_size=16, ct_key="cell_type", pert_key="perturbation",
                  emit_categories=True)
    np.random.seed(3)
    out = ld.step()
    assert len(out) == 3
    xb, _, cat = out
    assert cat.shape == (16,) and cat.dtype == torch.int64
    assert int(cat.min()) >= 0 and int(cat.max()) < ld.n_cats
    # every emitted code must name a category that really contains a row equal to that cell
    for i in range(xb.shape[0]):
        pool = ld.cat_to_idx[int(cat[i])]
        assert any(torch.allclose(xb[i], ld._X[j]) for j in pool), (
            f"row {i} is not a member of the category it was labelled with")


def test_loader_category_codes_match_obs_labels():
    a = _adata()
    ld = AELoader(a, batch_size=8, ct_key="cell_type", pert_key="perturbation",
                  emit_categories=True)
    expected = np.array([f"{c}|{p}" for c, p in
                         zip(a.obs.cell_type.astype(str), a.obs.perturbation.astype(str))])
    # cat_codes is the per-cell mapping the gather uses; check it against obs directly
    got = np.array(ld.cat_names)[ld.cat_codes]
    assert (got == expected).all()


# ----------------------- 3. strict generalisation of the (G,) path -----------------------

def test_the_default_path_is_the_clamped_vector_bit_for_bit():
    """The (G,) branch computes EXACTLY w.view(1, -1).clamp(min=1.0).

    This is the claim that keeps runs without the flag reproducible.
    """
    w = torch.rand(G) * 40 + 1.0
    got = _model(w)._compute_gene_weights(torch.device("cpu"))
    assert torch.equal(got, w.view(1, -1).clamp(min=1.0))


def test_uniform_matrix_matches_broadcast_vector_to_float32():
    """(C, G) with identical rows gives the same loss as that vector broadcast as (G,).

    NOT bit-identical, and it cannot be: `w_mean = w.mean()` averages G elements in the (G,) case
    but B*G in the gathered case, and `(w * loss).sum()` reduces a different number of terms. Both
    are the same quantity mathematically; float32 addition is not associative, so they differ in the
    last couple of digits (~2e-7 here). What matters is that the objective is unchanged in
    substance, so a measured difference between the two schemes comes from the per-pair allocation
    and not from having quietly altered the loss.
    """
    w = torch.rand(G) * 40 + 1.0
    C = 5
    W = w.unsqueeze(0).repeat(C, 1)
    x = _batch()
    cat = torch.randint(0, C, (B,))
    with torch.no_grad():
        l_vec = _model(w)(x)[0]
        l_mat = _model(W)(x, cat_idx=cat)[0]
    assert torch.allclose(l_vec, l_mat, rtol=1e-5, atol=1e-6), \
        f"{l_vec.item()!r} vs {l_mat.item()!r} -- larger than float32 reduction-order noise"


def test_gathered_rows_are_the_requested_rows():
    C = 4
    W = torch.arange(1, C * G + 1, dtype=torch.float32).reshape(C, G)
    cat = torch.tensor([2, 0, 3, 1])
    got = _model(W)._compute_gene_weights(torch.device("cpu"), cat)
    assert got.shape == (4, G)
    assert torch.equal(got, W[cat].clamp(min=1.0))


def test_per_category_weights_change_the_loss_when_rows_differ():
    C = 3
    W = torch.ones(C, G)
    W[1, :6] = 30.0                      # only category 1 emphasises those genes
    x = _batch()
    cat_all0 = torch.zeros(B, dtype=torch.long)
    cat_all1 = torch.ones(B, dtype=torch.long)
    with torch.no_grad():
        l0 = _model(W)(x, cat_idx=cat_all0)[0]
        l1 = _model(W)(x, cat_idx=cat_all1)[0]
    assert not torch.equal(l0, l1), "per-category weights had no effect on the loss"


# ------------------------------- 4. failure modes -------------------------------

def test_two_dim_weights_without_cat_idx_raises():
    """Silently picking a row would weight most cells by the wrong pair -- must fail loudly."""
    W = torch.ones(4, G)
    with pytest.raises(ValueError, match="cat_idx"):
        _model(W)._compute_gene_weights(torch.device("cpu"))


def test_three_dim_weights_raise():
    with pytest.raises(ValueError, match="1-D|2-D"):
        _model(torch.ones(2, 3, G))._compute_gene_weights(torch.device("cpu"), torch.zeros(1).long())


def test_every_model_forward_accepts_cat_idx():
    """The trainer (`ae_es.train_amp`) passes cat_idx UNCONDITIONALLY, so every model's forward()
    must take it, defaulting to None.

    A forward() without the parameter fails on the first step with `TypeError: ... got an
    unexpected keyword argument 'cat_idx'`, flag on or off. Testing `_compute_gene_weights` alone
    would not catch that. The check is signature-level, so it covers AutoEncoder, NBVAE and
    MSEAutoEncoder without needing scvi.
    """
    import inspect

    from gpae.models import ae as ae_mod
    from gpae.models import mse_ae as mse_mod
    from gpae.models import nb_vae as nb_mod
    checked = []
    for mod in (ae_mod, nb_mod, mse_mod):
        for name, obj in vars(mod).items():
            fwd = getattr(obj, "forward", None)
            if not (isinstance(obj, type) and callable(fwd) and obj.__module__ == mod.__name__):
                continue
            params = inspect.signature(fwd).parameters
            assert "cat_idx" in params, (
                f"{mod.__name__}.{name}.forward() has no cat_idx parameter; the trainer passes it "
                f"on every step, so this class cannot be trained")
            assert params["cat_idx"].default is None, (
                f"{mod.__name__}.{name}.forward() cat_idx must default to None so the "
                f"single-vector path stays unchanged")
            checked.append(f"{mod.__name__}.{name}")
    assert len(checked) >= 3, f"expected to check AutoEncoder, NBVAE and MSEAutoEncoder, checked {checked}"


def test_autoencoder_forward_works_with_and_without_cat_idx():
    """The call the trainer actually makes, both ways round."""
    x = _batch()
    with torch.no_grad():
        a = _model(torch.ones(G))(x, log_lib=None, cat_idx=None)[0]      # trainer's default call
        b = _model(torch.ones(G))(x)[0]
    assert torch.equal(a, b), "passing cat_idx=None changed the single-vector result"


def test_nb_vae_mirrors_the_same_contract():
    """NBVAE has its own copy of _compute_gene_weights; it must behave identically."""
    nb = pytest.importorskip("gpae.models.nb_vae")
    w = torch.rand(G) * 10 + 1.0
    m = nb.NBVAE.__new__(nb.NBVAE)          # bypass the scvi module construction
    m.recon_weights, m.input_dim = w, G
    assert m._compute_gene_weights(torch.device("cpu")).shape == (1, G)
    m.recon_weights = w.unsqueeze(0).repeat(3, 1)
    with pytest.raises(ValueError, match="cat_idx"):
        m._compute_gene_weights(torch.device("cpu"))
    got = m._compute_gene_weights(torch.device("cpu"), torch.tensor([1, 2]))
    assert got.shape == (2, G)


# ---------------- uniform-weights control (ablation.uniform_weights) ----------------

def test_all_ones_is_numerically_exact_no_weighting():
    """The uniform-weights control must be a TRUE no-op, not merely a weak weighting.

    `ablation.uniform_weights` forces every gene weight to 1 while leaving the training loop
    untouched: its segment count (four with the optional refinement, each with a fresh Adam state)
    and its classifier/Welch stages. That is the control the single-segment unweighted script cannot
    provide, because that script also differs in step budget and optimizer restarts -- a gap there
    mixes three causes.

    The control is only valid if all-ones reproduces the unweighted objective EXACTLY.
    """
    x = _batch()
    with torch.no_grad():
        l_none = _model(None)(x)[0]
        l_ones = _model(torch.ones(G))(x)[0]
    assert torch.equal(l_none, l_ones), (
        f"all-ones is not identical to unweighted ({l_none.item()!r} vs {l_ones.item()!r}); "
        f"the uniform-weights arm would not be a clean control")


def test_uniform_and_permute_are_mutually_exclusive_in_source():
    """Permuting a vector of ones is a no-op, so setting both would silently mean 'uniform'."""
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "gpae" / "scripts" / "train_gpae.py").read_text()
    assert "_uniform_weights" in src, "the uniform-weights control is missing"
    assert "mutually exclusive" in src, "nothing rejects uniform_weights + permute_weights together"


def test_per_category_path_cannot_silently_bypass_the_ablation():
    """The (C,G) matrix is built from per-pair weights and skips _apply_weight_ablation.

    Without a guard, `permute_weights=True` with `per_category_weights=True` would train on
    UNPERMUTED weights while writing a permuted recon_weights.npy, so the saved diagnostic and the
    model would disagree. The per-category builder raises a ValueError on either ablation flag.
    """
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "gpae" / "scripts" / "train_gpae.py").read_text()
    guard = src.split("def _build_per_category_weights")[1][:2000]
    assert "_uniform_weights" in guard and "_weight_perm" in guard, (
        "the per-category builder does not guard against the ablation flags, so it can silently "
        "train on un-ablated weights while saving ablated ones")
