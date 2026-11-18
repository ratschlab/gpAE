"""scVI-style NB-VAE backbone, wrapping ``scvi.module.VAE``.

This mirrors the :class:`~gpae.models.ae.AutoEncoder` forward/encode contract so it
drops into ``train_amp``, the iterative pipeline, the standalone trainer and the
reconstruction script unchanged.  The *generative model* (encoder, decoder,
NB/ZINB likelihood, per-gene dispersion, observed library size, ``log_variational``
input) is scVI's exact ``scvi.module.VAE`` — the bare ``nn.Module`` with none of
the PyTorch-Lightning training machinery.  We override only:

* the reconstruction aggregation — per-gene **feature weighting**, identical to
  the hurdle-CRPS path (``ae.py`` ``(w * nll).sum() / (norm * w_mean)``), and
* the loss balance — a KL term (with optional linear warmup) replacing the
  hurdle ``beta * ||z||^2`` regulariser.

Input contract: ``forward()`` and ``encode()`` receive **raw counts**
(float tensor ``[B, G]``).  ``scvi.module.VAE`` applies ``log_variational``
(``log1p``) internally for the encoder and derives the observed library size
(``counts.sum(1)``) internally — so we just feed counts.

The whole forward runs in float32 (autocast disabled) because the NB/ZINB
``log_prob`` is unstable in bfloat16; the network is a small 512-wide MLP so the
cost is negligible.
"""
from typing import Optional, Sequence

import torch
import torch.nn as nn
from torch.distributions import Normal, kl_divergence

from scvi.module import VAE

from gpae.models.ae import AEOutputs, AELosses


class NBVAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_units,                       # int n_hidden, or a list (first element is used)
        n_layers: int = 2,
        beta_kl: float = 1.0,
        dropout: float = 0.1,
        recon_weights: Optional[torch.Tensor] = None,
        likelihood: str = "nb",             # "nb" | "zinb"
        dispersion: str = "gene",
        kl_warmup_iters: int = 0,
    ):
        super().__init__()
        assert likelihood in ("nb", "zinb"), f"likelihood must be nb|zinb, got {likelihood!r}"
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.beta_kl = float(beta_kl)
        self.kl_warmup_iters = int(kl_warmup_iters)
        # plain attribute (not a buffer/param), reassigned each outer iteration by the pipeline
        self.recon_weights = recon_weights

        # hidden_units may be an int (n_hidden directly) or any sequence — a Python
        # list/tuple OR an OmegaConf ListConfig from Hydra; take the first element.
        if isinstance(hidden_units, (int, float)):
            n_hidden = int(hidden_units)
        else:
            n_hidden = int(hidden_units[0])

        # scVI's exact generative model.  n_batch=1 (+ batch_index 0) reproduces the
        # no-batch-key setup; use_observed_lib_size=True → library = counts.sum(1).
        self.vae = VAE(
            n_input=self.input_dim,
            n_batch=1,
            n_labels=0,
            n_latent=self.latent_dim,
            n_hidden=n_hidden,
            n_layers=int(n_layers),
            dropout_rate=float(dropout),
            dispersion=dispersion,
            gene_likelihood=likelihood,
            log_variational=True,
            use_observed_lib_size=True,
            latent_distribution="normal",
        )

        # KL-warmup step counter (not persisted; train_amp manages its own restart logic)
        self.register_buffer("_kl_step", torch.zeros((), dtype=torch.long), persistent=False)

    # ---- gene weighting (mirrors AutoEncoder._compute_gene_weights) ----
    def _compute_gene_weights(self, device, cat_idx=None):
        """(1, G) broadcast for a shared vector, (B, G) gathered for per-category weights.

        Kept deliberately identical to ``AutoEncoder._compute_gene_weights`` -- see the docstring
        there for the two shapes and why ``cat_idx`` is required for the 2-D case rather than
        defaulting to some row.
        """
        if self.recon_weights is None:
            return torch.ones(1, self.input_dim, device=device)
        w = self.recon_weights.to(device)
        if w.dim() == 1:
            return w.view(1, -1).clamp(min=1.0)
        if w.dim() != 2:
            raise ValueError(
                f"recon_weights must be 1-D (G,) or 2-D (C, G), got {tuple(w.shape)}")
        if cat_idx is None:
            raise ValueError(
                "recon_weights is 2-D (per-category) but no cat_idx was passed to forward(). "
                "Build the loader with emit_categories=True so each batch carries its category "
                "codes, and pass them through.")
        return w.index_select(0, cat_idx.to(device).long()).clamp(min=1.0)

    def _beta(self) -> float:
        if self.kl_warmup_iters <= 0:
            return self.beta_kl
        frac = float(self._kl_step.item()) / float(self.kl_warmup_iters)
        return self.beta_kl * min(1.0, frac)

    @staticmethod
    def _batch_index(x):
        return torch.zeros(x.shape[0], 1, device=x.device, dtype=torch.long)

    def encode(self, x):
        """``x`` = raw counts ``[B, G]``; returns the deterministic posterior mean."""
        bi = self._batch_index(x)
        dev_type = "cuda" if x.is_cuda else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            inf = self.vae.inference(x.float(), bi)
        return inf["qz"].loc

    @torch.no_grad()
    def decode(self, z, library=None, sample=False, lognorm=True, target_sum=1e4):
        """Gene expression from a latent code -- the inverse of :meth:`encode`.

        Usable on a latent you have altered (a trajectory model's output, an arithmetic
        edit, an interpolation), as long as the dimension and column order are unchanged.

        scVI's generative model produces counts, not log-normalised expression:
        ``px.mean = px_scale * library``, so a library size is needed to leave latent
        space. It matters only for the count-scale outputs, though -- with the default
        ``lognorm=True`` the subsequent ``normalize_total`` divides by the row sum and the
        library cancels exactly (verified: two libraries three orders of magnitude apart
        agree to 5e-7). So pass ``library`` when you want raw counts or a sample at a
        realistic depth; ignore it when you want expression in ``.X`` space.

        Parameters
        ----------
        z : Tensor, shape (B, latent_dim)
        library : Tensor or float, optional
            Total counts per cell on the **natural** scale (not logged). Default 1e4.
            Has no effect when ``lognorm=True`` and ``sample=False`` -- see above.
        sample : bool
            Draw once from the fitted NB instead of taking ``px.mean``. Matches the data's
            dispersion (as the reconstruction benchmark does); leave off for a smooth
            expected profile.
        lognorm : bool
            Apply ``normalize_total(target_sum) + log1p`` so the output lands in the same
            log-normalised space as ``adata.X``, matching ``reconstruct_nb_lognorm``.
            Set False for raw expected counts.

        Returns
        -------
        Tensor, shape (B, n_genes)
        """
        z = z.float()
        B = z.shape[0]
        dev = z.device
        if library is None:
            library = torch.full((B, 1), 1e4, device=dev)
        elif not torch.is_tensor(library):
            library = torch.full((B, 1), float(library), device=dev)
        else:
            library = library.to(dev).float().reshape(B, 1)
        bi = torch.zeros(B, 1, device=dev, dtype=torch.long)
        gen = self.vae.generative(z, library.log(), bi)   # scvi takes the LOG library
        px = gen["px"]
        out = px.sample().round() if sample else px.mean
        if lognorm:
            tot = out.sum(dim=1, keepdim=True).clamp(min=1e-8)
            out = torch.log1p(out / tot * target_sum)
        return out

    def forward(self, x, bin_indices=None, labels=None, log_lib=None, cat_idx=None):
        """``x`` = raw counts ``[B, G]``.  ``log_lib`` is ignored (library is observed
        internally by scvi.module.VAE).

        ``cat_idx`` is the per-cell (CT x pert) category code, needed only when
        ``recon_weights`` is a 2-D (C, G) matrix.  The signature must accept it even when it is
        None, because the trainer passes it unconditionally.
        """
        counts = x
        B, G = counts.shape[:2]
        bi = self._batch_index(counts)
        dev_type = "cuda" if counts.is_cuda else "cpu"

        # NB/ZINB is unstable in bf16 — run the whole VAE forward + loss in float32.
        with torch.autocast(device_type=dev_type, enabled=False):
            counts = counts.float()
            inf = self.vae.inference(counts, bi)
            gen = self.vae.generative(inf["z"], inf["library"], bi)
            px = gen["px"]
            qz = inf["qz"]

            nll_cg = -px.log_prob(counts)                       # [B, G] per-gene NLL
            w = self._compute_gene_weights(counts.device, cat_idx)   # [1, G] or [B, G]
            w_mean = w.mean()
            # Sum over genes (scVI's reconstruction), mean over the batch, with the
            # hurdle-CRPS w_mean normalization so feature weighting stays scale-balanced.
            # With w==1 this reduces EXACTLY to scVI's per-cell summed NLL → beta_kl=1.0
            # is the standard ELBO.  (Dividing additionally by G would force beta_kl≈1/G.)
            recon = (w * nll_cg).sum() / (B * w_mean)

            kl = kl_divergence(qz, Normal(0.0, 1.0)).sum(-1).mean()

            beta = self._beta()
            total = recon + beta * kl

            # expected counts — kept in count space so train_amp's inline monitoring
            # (nonzero_mse / nonzero_corr vs the count input) is self-consistent.
            # reconstruct.py converts this to log-norm for the recon benchmarks.
            mu = px.mean                                        # expected counts [B, G]

        if self.training:
            self._kl_step += 1

        out_mask = (w > 1.0 + 1e-6).float()
        zero = torch.zeros((), device=counts.device)
        outputs = AEOutputs(
            recon=mu.detach(),
            code=qz.loc.detach(),
            x=counts,
            mask=out_mask,
        )
        losses = AELosses(
            mse=nll_cg.mean().detach(),     # unweighted mean NLL (monitoring)
            pinball=recon.detach(),         # weighted reconstruction term
            reg=kl.detach(),                # KL term
            bern=zero,                      # unused on this backbone
            total=total,
        )
        return total, losses, outputs
