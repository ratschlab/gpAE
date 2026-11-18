from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Sequence
import numpy as np

@dataclass
class AEOutputs:
    recon: torch.Tensor
    code: torch.Tensor
    x: torch.Tensor
    mask: torch.Tensor
    q_hat: Optional[torch.Tensor] = None
    logit0: Optional[torch.Tensor] = None
    pi0: Optional[torch.Tensor] = None

@dataclass
class AELosses:
    mse: torch.Tensor
    pinball: torch.Tensor
    reg: torch.Tensor
    bern: torch.Tensor
    total: torch.Tensor


class AutoEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        encoder_net: nn.Module = None,
        hidden_units=None,
        quantiles: Optional[Sequence[float]] = None,
        recon_strategy: str = "sample",
        beta: float = 0.0,
        dropout: float = 0.0,
        mse: nn.Module = None,
        recon_weights: Optional[torch.Tensor] = None,
        lib_size_conditioning: bool = False,
    ):
        super().__init__()
        assert recon_strategy in ("median", "mean", "sample", "shared")
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.beta = beta
        self.recon_weights = recon_weights
        self.lib_size_conditioning = lib_size_conditioning

        if quantiles is None or len(quantiles) == 0:
            raise ValueError("quantiles must be provided")
        q = torch.tensor(quantiles, dtype=torch.float32)
        self.K = len(q)
        self.register_buffer("taus", q.view(1, 1, self.K))
        self.median_idx = int(torch.argmin(torch.abs(q - 0.5)))
        self.recon_strategy = recon_strategy

        self.mse = nn.MSELoss(reduction="none") if mse is None else mse

        if encoder_net is None:
            assert hidden_units is not None
            encoder_net = self.build_mlp(input_dim, latent_dim, hidden_units, dropout)
        self.encoder_net = encoder_net
        assert hidden_units is not None

        # Decoder input: latent code + optional library-size scalar
        dec_input_dim = latent_dim + (1 if lib_size_conditioning else 0)

        self.dec_q_net = self.build_mlp(dec_input_dim, input_dim * self.K, hidden_units[::-1], dropout)
        self.dec_zero = nn.Sequential(
            self.build_mlp(dec_input_dim, hidden_units[0], hidden_units[::-1][1:], dropout),
            nn.Linear(hidden_units[0], input_dim),
        )

    def build_mlp(self, dinput, doutput, hidden_units, dropout=0.0):
        layers, cur = [], dinput
        for h in hidden_units:
            layers += [nn.Linear(cur, h), nn.ReLU(inplace=True)]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            cur = h
        layers.append(nn.Linear(cur, doutput))
        return nn.Sequential(*layers)

    def encode(self, x):
        return self.encoder_net(x)

    def _dec_input(self, code, log_lib=None):
        """Optionally concatenate library size to latent code for decoder input."""
        if self.lib_size_conditioning and log_lib is not None:
            if log_lib.dim() == 1:
                log_lib = log_lib.unsqueeze(-1)
            return torch.cat([code, log_lib], dim=-1)
        return code

    def decode_quantiles(self, z):
        B = z.size(0)
        deltas = F.relu(self.dec_q_net(z))
        q_hat = deltas.view(B, self.input_dim, self.K).cumsum(-1)
        return q_hat

    def decode_hurdle_quantiles(self, z):
        return self.decode_quantiles(z)

    @torch.no_grad()
    def decode(self, z, log_lib=None, recon_strategy=None, zero_gate="expected"):
        """Gene expression from a latent code, in the log-normalised space of ``.X``.

        The inverse of :meth:`encode`, and the same assembly ``forward`` uses -- quantile
        head, zero gate, then the hurdle reconstruction -- but starting from ``z`` rather
        than from data. That makes it usable on a latent you have altered (a trajectory
        model's output, an arithmetic edit, an interpolation), as long as the dimension
        and column order are unchanged.

        Parameters
        ----------
        z : Tensor, shape (B, latent_dim)
        log_lib : Tensor, optional, shape (B,) or (B, 1)
            Required when the model was trained with ``lib_size_conditioning``. Must be
            standardised the way it was at training time -- use the ``lib_mean`` /
            ``lib_std`` stored in the checkpoint. Zeros mean "an average-library cell".
        recon_strategy : {"median", "mean", "sample"}, optional
            Overrides the instance setting for this call only: how the positive tail is
            summarised from the quantile head.
        zero_gate : {"expected", "sample"}
            What to do with the Bernoulli zero gate. ``"expected"`` (default) returns
            ``(1 - pi0) * x_pos``, which is deterministic -- two calls on the same z agree,
            so a decoded edit can be compared against a decoded baseline. ``"sample"``
            draws the gate, reproducing the data's zero-inflation; that is what training
            and ``reconstruct.py`` do, and it makes every call different.

        Returns
        -------
        Tensor, shape (B, n_genes)
        """
        if self.lib_size_conditioning and log_lib is None:
            raise ValueError(
                "this model was trained with lib_size_conditioning; pass log_lib "
                "(standardised with the checkpoint's lib_mean/lib_std, or zeros for an "
                "average-library cell)")
        if zero_gate not in ("expected", "sample"):
            raise ValueError(f"zero_gate must be 'expected' or 'sample', got {zero_gate!r}")
        dec_input = self._dec_input(z, log_lib)
        q_hat = self.decode_quantiles(dec_input)
        pi0 = torch.sigmoid(self.dec_zero(dec_input))

        prev = self.recon_strategy
        if recon_strategy is not None:
            self.recon_strategy = recon_strategy
        try:
            if zero_gate == "sample":
                return self._reconstruct_from_hurdle_quantiles(q_hat, pi0=pi0)
            # Deterministic expectation of the hurdle: P(nonzero) * positive value.
            x_pos = self._reconstruct_from_hurdle_quantiles(q_hat, pi0=None)
            return (1.0 - pi0) * x_pos
        finally:
            self.recon_strategy = prev

    @staticmethod
    def _inverse_cdf_piecewise(u, q_hat, taus, eps: float = 1e-8):
        tau_vec = taus.view(-1)
        K = tau_vec.numel()
        u = u.clamp(min=tau_vec[0].item(), max=tau_vec[-1].item() - eps)
        idx = (u.unsqueeze(-1) >= tau_vec).sum(dim=-1) - 1
        idx = idx.clamp(0, K - 2)
        tau_lo = tau_vec[idx]
        tau_hi = tau_vec[idx + 1]
        q_lo = q_hat.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
        q_hi = q_hat.gather(-1, (idx + 1).unsqueeze(-1)).squeeze(-1)
        frac = (u - tau_lo) / (tau_hi - tau_lo + eps)
        return q_lo + frac * (q_hi - q_lo)

    def _reconstruct_from_hurdle_quantiles(self, q_hat, *, pi0=None):
        if self.recon_strategy == "median":
            x_pos = q_hat[:, :, self.median_idx]
        elif self.recon_strategy == "mean":
            mid = 0.5 * (q_hat[:, :, :-1] + q_hat[:, :, 1:])
            dtau = (self.taus[:, :, 1:] - self.taus[:, :, :-1])
            x_pos = (mid * dtau).sum(-1)
        else:
            tau_min = float(self.taus[..., 0])
            tau_max = float(self.taus[..., -1])
            u_tail = torch.rand(q_hat.size(0), q_hat.size(1), device=q_hat.device)
            u_tail = u_tail * (tau_max - tau_min) + tau_min
            x_pos = self._inverse_cdf_piecewise(u_tail, q_hat, self.taus)

        if pi0 is None:
            return x_pos

        zero_mask = (torch.rand_like(pi0) < pi0)
        return torch.where(zero_mask, torch.zeros_like(x_pos), x_pos)

    @staticmethod
    def crps_piecewise_linear(q_hat: torch.Tensor,
                              taus: torch.Tensor,
                              y: torch.Tensor) -> torch.Tensor:
        """
        Exact CRPS for piecewise-linear CDF defined by quantile regression.
        q_hat: (B, G, K), taus: (1, 1, K), y: (B, G) -> (B, G)
        """
        y_exp = y.unsqueeze(-1)
        tau_vec = taus.expand_as(q_hat)

        diff = y_exp - q_hat
        pinball = torch.where(diff >= 0,
                              tau_vec * diff,
                              (tau_vec - 1.0) * diff)

        dtau = tau_vec[..., 1:] - tau_vec[..., :-1]
        mid = 0.5 * (pinball[..., :-1] + pinball[..., 1:])
        crps = 2.0 * (mid * dtau).sum(dim=-1)
        return crps

    def _compute_gene_weights(self, device, cat_idx=None):
        """Per-gene reconstruction weights, as (1, G) broadcast or (B, G) gathered.

        `recon_weights` may take either shape:

          (G,)    ONE vector shared by every cell -- the original and default behaviour. The
                  pipeline builds it with an elementwise max over all (CT x pert) pairs
                  (`utils.compute_gene_weights`), so a cell is weighted by whichever pair won each
                  gene, not by its own pair.
          (C, G)  one vector PER category, gathered per cell through `cat_idx`, so each cell is
                  weighted by its own pair's genes. `cat_idx` is then required: without it there is
                  no way to know which row belongs to which cell, and quietly picking one would be
                  wrong, so it raises instead.

        Both shapes are clamped at 1.0, so a sub-background weight can never DOWN-weight a gene.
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

    def forward(self, x, bin_indices=None, labels=None, log_lib=None, cat_idx=None):
        code = self.encode(x)
        reg_term = code.pow(2).sum(dim=-1)

        dec_input = self._dec_input(code, log_lib)

        w = self._compute_gene_weights(x.device, cat_idx)
        B, G = x.shape[:2]
        # `w_mean` rescales the weighted loss back to roughly unweighted magnitude so `beta` and the
        # learning rate keep their meaning. With the (G,) vector it is a constant; with per-category
        # (C, G) weights it becomes the mean over the cells actually sampled, so the divisor now
        # varies from batch to batch. It is a single scalar over the whole batch, so RELATIVE
        # emphasis between cells and between genes is unaffected -- only the overall scale moves,
        # and it moves toward unweighted magnitude, which is the point of the term.
        w_mean = w.mean()
        # (1, G) broadcast or (B, G) per-cell; both index correctly downstream.
        out_mask = (w > 1.0 + 1e-6).float()

        q_hat = self.decode_quantiles(dec_input)
        logit0 = self.dec_zero(dec_input)
        pi0 = torch.sigmoid(logit0)

        is_zero = (x == 0).float()
        bern_all = F.binary_cross_entropy_with_logits(logit0, is_zero, reduction="none")

        nonzero_mask = (x != 0).float()
        crps_all = self.crps_piecewise_linear(q_hat, self.taus, x)
        crps_masked = crps_all * nonzero_mask

        n_nonzero = nonzero_mask.sum().clamp(min=1)

        bern = (w * bern_all).sum() / (B * G * w_mean)
        crps = (w * crps_masked).sum() / (n_nonzero * w_mean)

        recon = self._reconstruct_from_hurdle_quantiles(q_hat, pi0=pi0)
        mse_val = self.mse(recon, x).mean()
        total_loss = 0.5 * bern + crps + self.beta * reg_term.mean()

        outputs = AEOutputs(recon=recon, code=code, x=x, mask=out_mask,
                            q_hat=q_hat, logit0=logit0, pi0=pi0)
        losses = AELosses(
            mse=mse_val,
            pinball=crps,
            reg=reg_term.mean(),
            bern=bern,
            total=total_loss,
        )
        return total_loss, losses, outputs
