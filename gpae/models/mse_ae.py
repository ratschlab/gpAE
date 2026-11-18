"""Simple MSE autoencoder for benchmarking.

Same encoder architecture as the hurdle-CRPS AutoEncoder, but with a
standard single-head decoder and MSE loss.  Satisfies the same
forward-call contract as AutoEncoder so it works with train_amp()
unchanged.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Sequence

from gpae.models.ae import AEOutputs, AELosses


class MSEAutoEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_units: Sequence[int],
        beta: float = 0.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.beta = beta

        self.encoder_net = self._build_mlp(
            input_dim, latent_dim, hidden_units, dropout)
        self.decoder_net = nn.Sequential(
            self._build_mlp(latent_dim, input_dim, hidden_units[::-1], dropout),
            nn.ReLU(),  # gene expression is non-negative
        )

    @staticmethod
    def _build_mlp(dinput, doutput, hidden_units, dropout=0.0):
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

    def decode(self, z):
        return self.decoder_net(z)

    def forward(self, x, bin_indices=None, labels=None, log_lib=None, cat_idx=None):
        # log_lib is accepted (the shared train_amp loop passes it under
        # lib_size_conditioning) but ignored — the MSE AE does not model library size.
        # cat_idx is accepted for the same reason and ignored: train_amp passes it on every
        # step (None unless the loader emits category codes), and this model has no gene
        # weights for it to select. Without the parameter the model could not be trained by
        # gpae.train.ae_es.train_amp at all (TypeError on the first step).
        z = self.encode(x)
        recon = self.decode(z)

        mse = F.mse_loss(recon, x)
        reg = z.pow(2).sum(dim=-1).mean()
        total = mse + self.beta * reg
        zero = torch.tensor(0.0, device=x.device)

        outputs = AEOutputs(
            recon=recon, code=z, x=x,
            mask=torch.ones(1, self.input_dim, device=x.device),
        )
        losses = AELosses(
            mse=mse, pinball=zero, bern=zero, reg=reg, total=total,
        )
        return total, losses, outputs
