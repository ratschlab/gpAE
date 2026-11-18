import os

import numpy as np
import scipy.sparse as sp
import torch

# Host-memory pinning for the loader's resident matrices. Pinning buys asynchronous H2D
# copies, but the pages are locked, so a 35 GB dense .X becomes 35 GB the kernel can never
# reclaim -- which is exactly what puts a run over the top on the small GPU nodes (GP104 has
# 125 GB total and a full-file run was OOM-killed there at 125 GB). Set
# GPAE_PIN_HOST_MEMORY=0 to keep the same tensors unpinned. Values are untouched either way:
# pinning is an allocation property, not a numeric one. Default 1 = previous behaviour.
_PIN_DEFAULT = os.environ.get("GPAE_PIN_HOST_MEMORY", "1") not in ("0", "false", "False")


def _maybe_pin(t, pin):
    """pin_memory() when asked, identity otherwise. Same dtype, shape and values."""
    return t.pin_memory() if pin else t



class AELoader:
    """
    AE mini-batch sampler over (cell_type x perturbation) categories.
    - 'control' is just another category (no special handling).
    - Base sampling:
        * 'proportion' (default): p_c proportional to dataset frequency of category c
        * 'uniform':               p_c = 1 / (#categories)
    - 'boosts' multiply these base probabilities per category name "CT|PERT".

    Source matrix:
      * default (log-norm .X): densified once at construction and stored as a pinned
        CPU tensor; step() does fast integer indexing.
      * NB mode (counts_layer set): the raw-count layer is kept SPARSE on CPU (no full
        dense copy, no second pinned tensor) and only the small per-batch slice is
        densified in step(). This keeps the memory footprint at ~the sparse layer that
        adata already holds instead of an extra ~35 GB dense tensor — important for the
        large dense-ish perturbAI counts matrix.
    """
    def __init__(
        self,
        adata,
        batch_size: int,
        ct_key: str = "cell_type",
        pert_key: str = "perturbation",
        base_sampling: str = "proportion",
        boosts=None,
        log_lib: np.ndarray = None,
        counts_layer: str = None,
        pin: bool = None,
        emit_categories: bool = False,
    ):
        self.batch_size = int(batch_size)
        self.n_obs = adata.n_obs
        # When True, `step()` returns a THIRD element: the (CT x pert) category code of each
        # sampled cell, aligned to the returned rows. Needed only by per-category reconstruction
        # weights, where a cell must be weighted by its OWN pair's genes rather than by one vector
        # shared across the whole batch. Default False returns the 2-tuple every caller unpacks.
        self.emit_categories = bool(emit_categories)

        # Source matrix. NB mode keeps the count layer sparse (densify per batch); the
        # default log-norm path densifies + pins the whole matrix as before (unchanged).
        pin = _PIN_DEFAULT if pin is None else bool(pin)
        self._counts = None        # sparse CSR, densified per batch (NB mode)
        self._X = None             # full dense pinned tensor (default mode)
        if counts_layer is not None:
            M = adata.layers[counts_layer]
            if sp.issparse(M):
                self._counts = M.tocsr()                       # row-sliceable; no dense copy
                _shape, _gb = self._counts.shape, self._counts.data.nbytes / 1e9
                self._src = "counts(sparse, per-batch)"
            else:
                self._X = _maybe_pin(torch.from_numpy(np.asarray(M, dtype=np.float32)), pin)
                _shape, _gb = self._X.shape, self._X.element_size() * self._X.nelement() / 1e9
                self._src = "counts(dense, pinned)"
        else:
            X = adata.X
            if hasattr(X, "toarray"):
                X = X.toarray()
            X = np.asarray(X, dtype=np.float32)
            self._X = _maybe_pin(torch.from_numpy(X), pin)
            _shape, _gb = X.shape, X.nbytes / 1e9
            self._src = "X"

        # Optional library-size conditioning vector (pre-computed, standardised)
        if log_lib is not None:
            self._log_lib = _maybe_pin(torch.from_numpy(
                np.asarray(log_lib, dtype=np.float32)), pin)
        else:
            self._log_lib = None

        ct = adata.obs[ct_key].astype(str).to_numpy()
        pt = adata.obs[pert_key].astype(str).to_numpy()
        pair_names = np.array([f"{c}|{p}" for c, p in zip(ct, pt)], dtype=object)
        pair_cats = np.unique(pair_names)
        self.cat_names = list(pair_cats)
        name_to_code = {n: i for i, n in enumerate(self.cat_names)}
        self.cat_codes = np.array([name_to_code[n] for n in pair_names], dtype=np.int64)
        self.n_cats = len(self.cat_names)

        self.cat_to_idx = {c: np.where(self.cat_codes == c)[0] for c in range(self.n_cats)}
        self.counts = np.array([self.cat_to_idx[c].size for c in range(self.n_cats)], dtype=np.float64)

        base_sampling = base_sampling.lower()
        assert base_sampling in ("proportion", "uniform")
        self.base_sampling = base_sampling

        self._set_probs(boosts)

        print(f"Samples: {self.n_obs} | CT x Pert categories: {self.n_cats} | "
              f"{self._src}: {tuple(_shape)} ({_gb:.1f} GB)")

    def _set_probs(self, boosts):
        if self.base_sampling == "proportion":
            base = self.counts.copy()
            base[base < 0] = 0.0
            s = base.sum()
            base = base / s if s > 0 else np.ones_like(base) / len(base)
        else:
            base = np.ones(self.n_cats, dtype=np.float64) / max(self.n_cats, 1)

        mult = np.ones(self.n_cats, dtype=np.float64)
        if boosts is not None:
            if isinstance(boosts, dict):
                for k, v in boosts.items():
                    if k in self.cat_names:
                        mult[self.cat_names.index(k)] = float(v)
            else:
                arr = np.asarray(boosts, dtype=np.float64)
                assert arr.size == self.n_cats, "boosts must match n_categories"
                mult = arr

        w = base * mult
        w[self.counts <= 0] = 0.0
        s = w.sum()
        self.probs = (w / s) if s > 0 else np.ones_like(w) / max(len(w), 1)

    def configure_sampling(self, boosts=None, base_sampling: str | None = None):
        if base_sampling is not None:
            base_sampling = base_sampling.lower()
            assert base_sampling in ("proportion", "uniform")
            self.base_sampling = base_sampling
        self._set_probs(boosts)

    def step(self):
        B = self.batch_size
        chosen = np.random.choice(self.n_cats, size=B, replace=True, p=self.probs)
        counts = np.bincount(chosen, minlength=self.n_cats)

        idx_parts = []
        for c, k in enumerate(counts):
            if k <= 0:
                continue
            pool = self.cat_to_idx[c]
            if pool.size == 0:
                continue
            replace = pool.size < k
            idx_parts.append(np.random.choice(pool, size=int(k), replace=replace))

        if len(idx_parts) == 0:
            idx = np.random.choice(self.n_obs, size=B, replace=False)
        else:
            idx = np.concatenate(idx_parts)
            np.random.shuffle(idx)

        if self._counts is not None:                     # NB sparse mode: densify only this batch
            batch = torch.from_numpy(
                self._counts[idx].toarray().astype(np.float32, copy=False))
            out = (batch, None)
        elif self._log_lib is not None:
            out = (self._X[idx], self._log_lib[idx])
        else:
            out = (self._X[idx], None)
        if not self.emit_categories:
            return out
        # `cat_codes` is already a per-cell (CT x pert) code, so this is a plain gather on the SAME
        # `idx` the rows came from -- the alignment cannot drift, including in the no-category
        # fallback branch above, which draws raw row indices rather than sampling per category.
        return out + (torch.from_numpy(self.cat_codes[idx]),)
