from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Sequence, Tuple, Dict, List, Union
import math
import numpy as np
import scipy.stats as st
from scipy.special import digamma, polygamma
import hashlib
import os
import random
import concurrent.futures
import pandas as pd


def resolve_quantiles(train_params) -> List[float]:
    """Resolve quantiles from config: either an explicit list or quantile_depth n.

    If train_params.quantile_depth is set (integer n), generate quantiles as
    all multiples of 1/2^n plus border quantiles (0.01 and 0.99).
    E.g. n=2 → [0.01, 0.25, 0.5, 0.75, 0.99]
         n=3 → [0.01, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 0.99]
         n=5 → [0.01, 0.03125, 0.0625, ..., 0.96875, 0.99]

    Otherwise falls back to train_params.quantiles (explicit list).
    """
    depth = getattr(train_params, "quantile_depth", None)
    if depth is not None:
        n = int(depth)
        step = 1.0 / (2 ** n)
        inner = [round(i * step, 10) for i in range(1, 2 ** n)]
        quantiles = [0.01] + inner + [0.99]
        print(f"[quantiles] depth={n} → {len(quantiles)} quantiles: {quantiles}")
        return quantiles
    # Fall back to explicit list
    try:
        from omegaconf import OmegaConf
        q = OmegaConf.to_container(train_params.quantiles, resolve=True)
    except Exception:
        q = list(train_params.quantiles)
    print(f"[quantiles] explicit list → {len(q)} quantiles")
    return q


class WelchTEngine:
    """
    Weighted Welch's t per gene using r-based weights.

    ctrl_weight_mode controls how controls are weighted:
      - "unweighted" (original): controls get weight 1.
      - "r_matched": controls are weighted by the same r_oof from the
        (CT x pert) classifier (w_i = r_i^gamma).
    """

    def __init__(self,
                 min_pos_eff: float = 10.0,
                 min_ctrl_cells: int = 20,
                 min_var: float = 1e-6,
                 weight_gamma: float = 1.0,
                 ctrl_weight_mode: str = "r_matched",
                 eps: float = 1e-12,
                 variance_moderation: str = "s0",
                 se_moderation_quantile: float = 0.5):
        self.min_pos_eff = float(min_pos_eff)
        self.min_ctrl = int(min_ctrl_cells)
        self.min_var = float(min_var)
        self.gamma = float(weight_gamma)
        self.ctrl_weight_mode = ctrl_weight_mode
        self.eps = float(eps)
        self.se_moderation_quantile = float(se_moderation_quantile)
        self.variance_moderation = str(variance_moderation)

    def _prepX(self, X):
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X, dtype=np.float32)
        return X

    @staticmethod
    def _p_from_t(t, df):
        return 2.0 * st.t.sf(np.abs(t), df=df)

    @staticmethod
    def _bh_fdr(p):
        p = np.asarray(p, float)
        m = p.size
        if m == 0:
            return p
        order = np.argsort(p)
        ranks = np.arange(1, m + 1, dtype=float)
        q = np.empty_like(p)
        q[order] = np.minimum.accumulate((p[order][::-1] * m / ranks[::-1]))[::-1]
        return np.clip(q, 0.0, 1.0)

    def _weighted_stats(self, w, X):
        W = float(w.sum())
        W2 = float((w ** 2).sum())
        if W <= self.eps:
            return None
        n_eff = (W * W) / max(W2, self.eps)

        mu = (w[:, None] * X).sum(axis=0) / max(W, self.eps)

        denom = max(W - W2 / max(W, self.eps), self.eps)
        resid = X - mu
        s_num = (w[:, None] * (resid ** 2)).sum(axis=0)
        var = (s_num / denom).clip(self.min_var, None)

        return mu, var, n_eff

    # ------ eBayes (limma-style) variance moderation ------

    @staticmethod
    def _fit_ebayes_prior(var_g, d, min_d0=2.0, max_d0=1e6):
        """Fit scaled inverse chi-squared prior from per-gene variances.

        Uses trigamma matching (method of moments on log-variances).
        Returns (d0, s0_sq) — prior df and prior variance.
        """
        z = np.log(np.maximum(var_g, 1e-30))
        var_z = float(np.var(z, ddof=1))
        e_target = var_z - float(polygamma(1, d / 2.0))  # var(log) - trigamma(d/2)

        if e_target <= 1e-6:
            # Observed dispersion explained by sampling alone — no shrinkage
            return max_d0, float(np.median(var_g))

        # Solve trigamma(d0/2) = e_target via Newton's method
        x = 1.0 / e_target  # initial guess: trigamma(x) ≈ 1/x for large x
        for _ in range(50):
            f = float(polygamma(1, x)) - e_target
            fp = float(polygamma(2, x))  # tetragamma (negative)
            if abs(fp) < 1e-30:
                break
            x_new = x - f / fp
            x = max(x_new, 0.5)
            if abs(f) < 1e-12:
                break
        d0 = float(np.clip(2.0 * x, min_d0, max_d0))

        s0_sq = float(np.exp(np.mean(z) - float(digamma(d / 2.0)) + np.log(d / 2.0)))
        return d0, s0_sq

    @staticmethod
    def _moderate_variances(var_g, d, d0, s0_sq):
        """Shrink per-gene variances toward prior: posterior = (d*var + d0*s0²) / (d+d0)."""
        return (d * var_g + d0 * s0_sq) / (d + d0)

    def _compute_t_stats_ebayes(self, mu1, v1_mod, n1_eff, df1_aug,
                                      mu0, v0_mod, n0_eff, df0_aug):
        """Compute Welch t-stats using eBayes-moderated variances with augmented df."""
        se2 = v1_mod / max(n1_eff, 1.0) + v0_mod / max(n0_eff, 1.0)
        se = np.sqrt(np.maximum(se2, self.eps))
        delta = mu1 - mu0
        t = delta / se

        # Welch-Satterthwaite with augmented degrees of freedom
        a1 = v1_mod / max(n1_eff, 1.0)
        a0 = v0_mod / max(n0_eff, 1.0)
        df = (a1 + a0) ** 2 / np.maximum(
            a1 ** 2 / max(df1_aug, 1.0) + a0 ** 2 / max(df0_aug, 1.0),
            self.eps
        )

        p = self._p_from_t(t, df)
        q = self._bh_fdr(p)
        return delta, t, df, p, q

    # ------ s0-additive moderation (SAM-style) ------

    def _compute_t_stats_s0(self, mu1, v1, n1_eff, mu0, v0, n0_eff):
        """Compute s0-moderated Welch t-stats (additive median SE in denominator)."""
        se2 = v1 / max(n1_eff, 1.0) + v0 / max(n0_eff, 1.0)
        se = np.sqrt(np.maximum(se2, self.eps))
        delta = mu1 - mu0

        s0 = float(np.quantile(se, self.se_moderation_quantile))
        t = delta / (se + s0)

        # Welch-Satterthwaite df (unchanged — s0 is fixed, not random)
        n1m1_eff = max(n1_eff - 1.0, 1.0)
        n0m1_eff = max(n0_eff - 1.0, 1.0)
        num = se2 ** 2
        den = (((v1 / max(n1_eff, 1.0)) ** 2) / n1m1_eff
               + ((v0 / max(n0_eff, 1.0)) ** 2) / n0m1_eff)
        df = num / np.maximum(den, self.eps)

        p = self._p_from_t(t, df)
        q = self._bh_fdr(p)
        return delta, t, df, p, q

    # ------ unmoderated Welch ------

    def _compute_t_stats_none(self, mu1, v1, n1_eff, mu0, v0, n0_eff):
        """Compute standard (unmoderated) Welch t-stats."""
        se2 = v1 / max(n1_eff, 1.0) + v0 / max(n0_eff, 1.0)
        se = np.sqrt(np.maximum(se2, self.eps))
        delta = mu1 - mu0
        t = delta / se

        n1m1_eff = max(n1_eff - 1.0, 1.0)
        n0m1_eff = max(n0_eff - 1.0, 1.0)
        num = se2 ** 2
        den = (((v1 / max(n1_eff, 1.0)) ** 2) / n1m1_eff
               + ((v0 / max(n0_eff, 1.0)) ** 2) / n0m1_eff)
        df = num / np.maximum(den, self.eps)

        p = self._p_from_t(t, df)
        q = self._bh_fdr(p)
        return delta, t, df, p, q

    # ------ dispatch ------

    def _dispatch_t_stats(self, mu1, v1, n1_eff, mu0, v0, n0_eff):
        """Route to the appropriate t-stat computation based on variance_moderation."""
        if self.variance_moderation == "ebayes":
            d1 = max(n1_eff - 1.0, 1.0)
            d0_prior1, s0_sq1 = self._fit_ebayes_prior(v1, d1)
            v1_mod = self._moderate_variances(v1, d1, d0_prior1, s0_sq1)

            d0_res = max(n0_eff - 1.0, 1.0)
            d0_prior0, s0_sq0 = self._fit_ebayes_prior(v0, d0_res)
            v0_mod = self._moderate_variances(v0, d0_res, d0_prior0, s0_sq0)

            return self._compute_t_stats_ebayes(
                mu1, v1_mod, n1_eff, d1 + d0_prior1,
                mu0, v0_mod, n0_eff, d0_res + d0_prior0,
            )
        elif self.variance_moderation == "s0":
            return self._compute_t_stats_s0(mu1, v1, n1_eff, mu0, v0, n0_eff)
        else:
            return self._compute_t_stats_none(mu1, v1, n1_eff, mu0, v0, n0_eff)

    def _group_stats_sparse(self, r_indicator, X_sparse, group_mask, ctrl_mask_ct, ctrl_r=None):
        """Sparse-aware variant: only densifies needed rows."""
        group_mask = np.asarray(group_mask, bool)
        ctrl_mask_ct = np.asarray(ctrl_mask_ct, bool)

        n_ctrl_raw = int(ctrl_mask_ct.sum())
        if n_ctrl_raw < self.min_ctrl:
            return None

        X_ctrl = self._prepX(X_sparse[ctrl_mask_ct])

        use_weighted_ctrl = (
            self.ctrl_weight_mode == "r_matched"
            and ctrl_r is not None
            and len(ctrl_r) == n_ctrl_raw
        )
        if use_weighted_ctrl:
            ctrl_r_arr = np.asarray(ctrl_r, dtype=np.float32)
            w_ctrl = np.clip(ctrl_r_arr, 0.0, 1.0) ** self.gamma
            ctrl_stats = self._weighted_stats(w_ctrl, X_ctrl)
            if ctrl_stats is None:
                return None
            mu0, v0, n0_eff = ctrl_stats
        else:
            mu0 = X_ctrl.mean(axis=0)
            v0 = X_ctrl.var(axis=0, ddof=1).clip(self.min_var, None)
            n0_eff = float(n_ctrl_raw)

        idx = np.where(group_mask)[0]
        if idx.size == 0:
            return None

        w_raw = np.asarray(r_indicator, dtype=np.float32)[idx]
        w = np.clip(w_raw, 0.0, 1.0) ** self.gamma
        if not np.isfinite(w).all() or w.sum() <= self.eps:
            return None

        X_pos = self._prepX(X_sparse[group_mask])

        pert_stats = self._weighted_stats(w, X_pos)
        if pert_stats is None:
            return None
        mu1, v1, n1_eff = pert_stats

        if n1_eff < self.min_pos_eff:
            return None

        delta, t, df, p, q = self._dispatch_t_stats(mu1, v1, n1_eff, mu0, v0, n0_eff)
        return delta, t, df, p, q, int(np.floor(n1_eff)), int(np.floor(n0_eff))


# =======================================================================================
# ======== Gene weighting (Hill equation) ===============================================
# =======================================================================================

def _compute_pair_gene_weights(
    ct_name: str, p_name: str,
    genes_in: np.ndarray, pvals_in: np.ndarray,
    gene_to_idx: Dict[str, int],
    alpha: float, W_max: float, n_hill: float,
    B_max: Optional[float], collect_diag: bool,
    breadth_norm: str = "none",
    breadth_w_threshold: float = 10.0,
    pair_mass_knee: Optional[float] = None,
    pair_mass_gamma: float = 0.0,
) -> Optional[Dict]:
    """Compute per-gene weights for one (CT x pert) pair using the Hill equation.

    Parameters
    ----------
    breadth_norm : str
        Per-pair breadth normalisation.  ``"none"`` (default, backward-compat)
        disables it.  ``"sqrt"`` divides each gene's excess by sqrt(n_sig),
        ``"log"`` by log2(n_sig + 1).  n_sig is the number of genes in this
        pair whose raw Hill weight exceeds *breadth_w_threshold*.
    breadth_w_threshold : float
        Minimum raw Hill weight to count a gene as "significant" for the
        breadth normalisation (default 10.0).
    pair_mass_knee : float or None
        Knee of the one-sided power taper on this pair's total excess mass.
        ``None`` (default) falls back to *B_max*, which together with
        ``pair_mass_gamma=0.0`` reproduces the historical hard clip EXACTLY.
    pair_mass_gamma : float
        Taper exponent in [0, 1).  Above the knee the pair's mass becomes
        ``knee * (total_excess / knee) ** gamma``.  ``0.0`` is the hard clip
        (all pairs above the knee flattened to it); larger values compress the
        upper tail while preserving the ordering among strong pairs.  The taper
        is ONE-SIDED: a pair whose mass is at or below the knee is never
        touched, so no pair can gain weight and no noise mass is injected.
    """
    G = max(len(pvals_in), 1)
    K_p = -np.log10(max(alpha / G, 1e-300))

    pvals = np.clip(pvals_in.astype(np.float64), 1e-300, 1.0)
    s = -np.log10(pvals)
    s_n = np.power(s, n_hill)
    K_n = float(K_p ** n_hill)
    w_pg = 1.0 + (W_max - 1.0) * s_n / (K_n + s_n)

    # --- breadth normalisation: penalise pairs with many significant genes ---
    if breadth_norm != "none":
        n_sig = int(np.sum(w_pg > breadth_w_threshold))
        if n_sig > 1:
            if breadth_norm == "sqrt":
                divisor = np.sqrt(n_sig)
            elif breadth_norm == "log":
                divisor = np.log2(n_sig + 1)
            else:
                raise ValueError(f"Unknown breadth_norm: {breadth_norm!r}")
            w_pg = 1.0 + (w_pg - 1.0) / divisor

    excess = w_pg - 1.0
    total_excess = float(excess.sum())
    # One-sided power taper on the pair's total mass.  knee=B_max, gamma=0.0 is
    # the historical hard clip; a lower knee makes the cap actually bite and a
    # gamma > 0 compresses the tail instead of flattening it.
    _knee = B_max if pair_mass_knee is None else float(pair_mass_knee)
    if _knee is not None and total_excess > _knee and total_excess > 0:
        target = _knee if pair_mass_gamma <= 0.0 else (
            _knee * (total_excess / _knee) ** float(pair_mass_gamma))
        scale = target / total_excess
        w_pg = 1.0 + excess * scale
        total_excess = float(target)

    gidxs = np.array([gene_to_idx.get(str(g), -1) for g in genes_in], dtype=np.intp)
    valid = gidxs >= 0
    valid_gidxs = gidxs[valid]
    valid_w_pg = w_pg[valid].astype(np.float32)

    diag_rows = None
    if collect_diag:
        diag_rows = [
            {
                "ct": ct_name, "pert": p_name, "gene": str(genes_in[i]),
                "pval": float(pvals[i]), "s": float(s[i]),
                "K_p": float(K_p), "w_pg": float(w_pg[i]),
            }
            for i in range(len(genes_in))
        ]

    return {
        "pair_key": f"{ct_name}|{p_name}",
        "total_excess": total_excess,
        "valid_gidxs": valid_gidxs,
        "valid_w_pg": valid_w_pg,
        "pair_weights": w_pg[valid],
        "diag_rows": diag_rows,
    }


def _gini(values: np.ndarray) -> float:
    """Gini coefficient of a non-negative array. 0 = perfect equality, 1 = max inequality."""
    v = np.sort(values)
    n = len(v)
    if n == 0 or v.sum() == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2 * (index * v).sum() / (n * v.sum())) - (n + 1) / n)


def compute_pair_boosts(
    excess_by_pair: Dict[str, float],
    weights_by_pair: Dict[str, np.ndarray],
    base_boost: float = 1.0,
    max_boost: float = 5.0,
    boost_profile: str = "monotone",
    hump_center: float = 0.80,
    hump_width: float = 0.15,
) -> Dict[str, float]:
    """
    Boost sampling for pairs with concentrated signal (specific small effects).

    specificity_score = total_excess * gini(gene_weights_above_1)

    High Gini = weights concentrated in few genes = specific effect.
    A pair with 3 genes at weight 50 gets boosted more than a pair
    with 100 genes at weight 2, even if total excess is similar.

    Parameters
    ----------
    boost_profile : str
        ``"monotone"`` (default, backward-compatible) ramps the boost linearly
        with the pair's specificity RANK, so the strongest pairs are sampled
        most.  ``"hump"`` instead peaks on an intermediate band of the rank
        distribution: strong pairs are already detected by any method, so the
        oversampling is spent on borderline pairs instead.  Both endpoints of
        the hump decay to *base_boost*.
    hump_center, hump_width : float
        Centre and Gaussian width of the hump, in rank-fraction units [0, 1].
        Only used when ``boost_profile == "hump"``.
    """
    if not excess_by_pair:
        return {}

    pairs = list(excess_by_pair.keys())
    scores = np.zeros(len(pairs), dtype=np.float64)

    for i, p in enumerate(pairs):
        total_excess = excess_by_pair[p]
        if total_excess <= 0:
            scores[i] = 0.0
            continue
        w = weights_by_pair.get(p, np.array([]))
        above_1 = w[w > 1.0 + 1e-6] if len(w) > 0 else np.array([])
        gini = _gini(above_1) if len(above_1) > 0 else 0.0
        scores[i] = total_excess * gini

    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(order), dtype=np.float64)

    n = len(pairs)
    if n > 1:
        rank_frac = ranks / (n - 1)
    else:
        rank_frac = np.array([1.0])

    if boost_profile == "monotone":
        shape = rank_frac
    elif boost_profile == "hump":
        # Gaussian bump on the rank axis: peaks at hump_center, decays to 0 at
        # both ends, so the strongest pairs lose their 5x oversampling.
        shape = np.exp(-0.5 * ((rank_frac - hump_center) / max(hump_width, 1e-6)) ** 2)
    else:
        raise ValueError(f"Unknown boost_profile: {boost_profile!r}")

    boosts = {}
    for i, p in enumerate(pairs):
        boosts[p] = base_boost + (max_boost - base_boost) * float(shape[i])

    return boosts


def compute_gene_weights(
    group_data,
    n_genes_total: int,
    genes_arr: np.ndarray,
    alpha: float = 0.05,
    W_max: float = 500.0,
    n_hill: float = 2.0,
    B_max: Optional[float] = None,
    iter_dir: Optional[str] = None,
    tag: str = "hill",
    breadth_norm: str = "none",
    breadth_w_threshold: float = 10.0,
    pair_mass_knee: Optional[float] = None,
    pair_mass_gamma: float = 0.0,
    boost_profile: str = "monotone",
    boost_range: Optional[Tuple[float, float]] = None,
    hump_center: float = 0.80,
    hump_width: float = 0.15,
    return_per_pair: bool = False,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Compute per-gene reconstruction weights using the Hill equation.

    For each (CT x pert) pair, computes:
        s_pg = -log10(pval)
        K_p  = -log10(alpha / G)
        w_pg = 1 + (W_max - 1) * s^n / (K^n + s^n)

    Aggregates across pairs via max per gene.
    Returns concentration-aware sampling boosts (Gini-based specificity).

    Parameters
    ----------
    group_data    : list of (ct_name, p_name, genes_arr_pair, pvals_arr) tuples
    n_genes_total : total number of genes in the dataset
    genes_arr     : (G,) array of gene names matching dataset column order
    alpha         : significance level (sets K_p threshold)
    W_max         : maximum weight (saturation level)
    n_hill        : Hill coefficient (steepness)
    B_max         : cap on total excess weight per (CT, pert) pair
    iter_dir      : if not None, write diagnostic files here
    tag           : prefix for diagnostic file names
    breadth_norm  : per-pair breadth normalisation — "none" (default),
                    "sqrt", or "log".  See _compute_pair_gene_weights.
    breadth_w_threshold : min raw Hill weight to count as significant gene
                          for the breadth normalisation (default 10.0)
    pair_mass_knee : knee of the one-sided power taper on per-pair total excess.
                     None (default) -> B_max, i.e. the historical hard clip.
    pair_mass_gamma : taper exponent; 0.0 (default) is the hard clip.
    boost_profile : "monotone" (default) or "hump" — see compute_pair_boosts.
    boost_range : (base, max) sampling boost range; None -> (1.0, 5.0).
    hump_center, hump_width : hump shape, only used when boost_profile="hump".
    return_per_pair : also return the UNCOLLAPSED per-pair weights (default False).
                    The max aggregation below is lossy by construction: it reduces every pair's
                    vector to one (G,) row, so a cell is weighted by whichever pair won each gene
                    rather than by its own pair.  With this flag the caller also receives the
                    per-pair vectors, which is what per-category weighting needs.  No extra
                    statistics are computed -- they already exist, the max simply discards them.

    Returns
    -------
    w_gene : (n_genes_total,) float32 array of reconstruction weights (min = 1.0)
    boosts : dict mapping "CT|pert" -> sampling boost factor
    per_pair : ONLY when return_per_pair=True -- dict "CT|pert" -> (gidxs, w) where `gidxs` are
               positions into the gene axis and `w` the matching weights.  Sparse on purpose: most
               pairs touch few genes, so a dense (C, G) array is the caller's choice to build.
    """
    gene_to_idx = {str(g): i for i, g in enumerate(genes_arr)}
    collect_diag = (iter_dir is not None)

    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(
                _compute_pair_gene_weights,
                ct_name, p_name, genes_in, pvals_in,
                gene_to_idx, alpha, W_max, n_hill, B_max, collect_diag,
                breadth_norm, breadth_w_threshold,
                pair_mass_knee, pair_mass_gamma,
            )
            for ct_name, p_name, genes_in, pvals_in in group_data
        ]
        results = [f.result() for f in futures]

    w_gene = np.ones(n_genes_total, dtype=np.float32)
    excess_by_pair: Dict[str, float] = {}
    weights_by_pair: Dict[str, np.ndarray] = {}
    per_pair: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    diag_rows = []

    for result in results:
        if result is None:
            continue
        excess_by_pair[result["pair_key"]] = result["total_excess"]
        weights_by_pair[result["pair_key"]] = result["pair_weights"]
        if return_per_pair:
            # kept BEFORE the max, which is where the per-pair information is otherwise lost
            per_pair[result["pair_key"]] = (result["valid_gidxs"], result["valid_w_pg"])
        if result["valid_gidxs"].size > 0:
            np.maximum.at(w_gene, result["valid_gidxs"], result["valid_w_pg"])
        if collect_diag and result["diag_rows"]:
            diag_rows.extend(result["diag_rows"])

    if collect_diag and diag_rows:
        pd.DataFrame(diag_rows).to_csv(
            os.path.join(iter_dir, f"gene_weights_{tag}.csv"), index=False
        )

    if collect_diag:
        mask_nontriv = w_gene > 1.0 + 1e-6
        n_upweighted = int(mask_nontriv.sum())
        summary_lines = [
            f"tag={tag}\n",
            f"alpha={alpha}, W_max={W_max}, n_hill={n_hill}, B_max={B_max}, breadth_norm={breadth_norm}, breadth_w_threshold={breadth_w_threshold}\n",
            f"pair_mass_knee={pair_mass_knee}, pair_mass_gamma={pair_mass_gamma}, boost_profile={boost_profile}, boost_range={boost_range}\n",
            f"n_genes_upweighted (w > 1.001) = {n_upweighted}\n",
            f"w_gene min={w_gene.min():.4f}, max={w_gene.max():.4f}, mean={w_gene.mean():.4f}\n",
        ]
        with open(os.path.join(iter_dir, f"gene_weights_{tag}_summary.txt"), "w") as f:
            f.writelines(summary_lines)
        if n_upweighted > 0:
            uw_idx = np.where(mask_nontriv)[0]
            uw_df = pd.DataFrame({
                "gene": genes_arr[uw_idx],
                "weight": w_gene[uw_idx],
            }).sort_values("weight", ascending=False)
            uw_df.to_csv(os.path.join(iter_dir, f"gene_weights_{tag}_genes.csv"), index=False)

    _bb, _mb = (1.0, 5.0) if boost_range is None else (float(boost_range[0]), float(boost_range[1]))
    boosts = compute_pair_boosts(
        excess_by_pair, weights_by_pair,
        base_boost=_bb, max_boost=_mb,
        boost_profile=boost_profile,
        hump_center=hump_center, hump_width=hump_width,
    )
    if return_per_pair:
        return w_gene, boosts, per_pair
    return w_gene, boosts


def reconstruct_nb_lognorm(model, counts_sparse, device, batch: int = 2048,
                           sample: bool = True, sample_latent: bool = False):
    """Reconstruct log-normalised GEX from an NB-VAE backbone.

    Shared by ``gpae/scripts/train_unweighted.py`` and ``gpae/scripts/reconstruct.py``.
    Decode from a latent, then either draw a single sample from the fitted NB/ZINB
    (``sample=True``, default) or take the expected counts ``px.mean``
    (``sample=False``); either way apply ``normalize_total(1e4)+log1p`` to land in the
    log-norm ``.X`` space.

    The latent is the posterior MEAN ``qz.loc`` by default (``sample_latent=False``), so
    the default readout is NOT scVI's: ``posterior_predictive_sample`` draws
    ``z ~ q(z|x)`` and then ``x ~ p(x|z)``, which adds the posterior's spread on top of
    the likelihood noise. ``sample_latent=True`` decodes from that draw instead --
    ``inf["z"]``, the ``qz.rsample()`` that ``VAE.inference`` already makes on every call
    and that ``VAE.sample`` decodes -- so ``sample_latent=True, sample=True`` is exactly
    scVI's ``posterior_predictive_sample`` (n_samples=1). The observed library size is
    used either way, and the random stream is the same (inference draws z on both paths).

    Use ``sample=True`` for the reconstruction benchmark: a single NB draw reproduces the
    data's dispersion, as the scVI and hurdle-CRPS recons are generated (both sample), so
    1-D-Wasserstein / Mantel / ICC are comparable. ``px.mean`` is the smooth expected
    value (under-dispersed vs the noisy data) and scores artificially poorly on
    distributional metrics. ``counts_sparse`` = raw integer counts
    (``adata.layers['counts']``); returns a dense float numpy array.
    """
    model.eval()
    recon_list = []
    with torch.no_grad():
        for s in range(0, counts_sparse.shape[0], batch):
            chunk = counts_sparse[s:s + batch]
            xb = torch.from_numpy(
                chunk.toarray().astype(np.float32) if hasattr(chunk, "toarray")
                else np.asarray(chunk, dtype=np.float32)
            ).to(device, non_blocking=True)
            bi = torch.zeros(xb.shape[0], 1, device=device, dtype=torch.long)
            inf = model.vae.inference(xb, bi)
            z = inf["z"] if sample_latent else inf["qz"].loc     # z ~ q(z|x) vs posterior mean
            gen = model.vae.generative(z, inf["library"], bi)
            px = gen["px"]
            x_out = px.sample().round() if sample else px.mean   # NB draw vs expected counts
            lib = x_out.sum(dim=1, keepdim=True).clamp(min=1.0)
            recon = torch.log1p(x_out / lib * 1e4)               # -> log-norm
            recon_list.append(recon.cpu())
    return torch.cat(recon_list, dim=0).numpy()


def extract_log_library_sizes(adata, column: str = None) -> np.ndarray:
    """Extract log1p-transformed library sizes from an AnnData object.

    Resolution order:
      1. Explicit *column* in ``adata.obs``
      2. Common column names: num_rna_umi, ncounts, n_counts, total_counts
      3. Sum of ``adata.layers['counts']`` (row sums)
      4. Raise ValueError

    Returns float32 array of shape ``(n_cells,)``.
    """
    from scipy import sparse as sp

    # 1. Explicit column
    if column and column in adata.obs.columns:
        raw = adata.obs[column].values.astype(np.float64)
        return np.log1p(raw).astype(np.float32)

    # 2. Common column names
    for cand in ("num_rna_umi", "ncounts", "n_counts", "total_counts"):
        if cand in adata.obs.columns:
            raw = adata.obs[cand].values.astype(np.float64)
            return np.log1p(raw).astype(np.float32)

    # 3. Counts layer
    if "counts" in adata.layers:
        X = adata.layers["counts"]
        if sp.issparse(X):
            raw = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
        else:
            raw = X.sum(axis=1).ravel().astype(np.float64)
        return np.log1p(raw).astype(np.float32)

    raise ValueError(
        "Cannot determine library sizes. Set model.lib_size_column to an "
        "obs column name, or ensure adata has a 'counts' layer. "
        f"Available obs columns: {list(adata.obs.columns[:20])}"
    )


def standardize_log_lib(
    log_lib: np.ndarray,
    mean: float = None,
    std: float = None,
) -> Tuple[np.ndarray, float, float]:
    """Z-standardise log-library sizes.

    If *mean*/*std* are None they are computed from *log_lib* (training set).
    Returns ``(standardised, mean, std)``.
    """
    if mean is None:
        mean = float(log_lib.mean())
    if std is None:
        std = float(log_lib.std())
    standardised = ((log_lib - mean) / (std + 1e-8)).astype(np.float32)
    return standardised, mean, std


def sigmoid_u(u: np.ndarray, center: float, scale: float) -> np.ndarray:
    s = max(scale, 1e-6)
    x = (u - center) / s
    return 1.0 / (1.0 + np.exp(-x))


def _encode_batched(model, X_sparse, device, batch=4096):
    """Encode a sparse (or dense) matrix batch-by-batch without full dense materialisation."""
    Z_list = []
    model.eval()
    with torch.no_grad():
        for s in range(0, X_sparse.shape[0], batch):
            chunk = X_sparse[s:s+batch]
            xb = torch.from_numpy(
                chunk.toarray().astype(np.float32) if hasattr(chunk, "toarray")
                else np.asarray(chunk, dtype=np.float32)
            ).to(device, non_blocking=True)
            Z_list.append(model.encode(xb).detach().cpu())
    return torch.cat(Z_list, dim=0).numpy()


def latent_global_scale(Z_ref, target_std):
    """Single global scalar s such that (s * Z_ref) has mean per-dim std == target_std.

    Structure-preserving (one scalar for all dims/cells), NOT per-dim z-scoring.
    Used to put a classifier-probe's latent input at its sweet-spot scale (~0.03).
    Returns 1.0 if the reference has no spread.
    """
    cur = float(np.std(np.asarray(Z_ref, dtype=np.float64), axis=0).mean())
    return (float(target_std) / cur) if cur > 0 else 1.0


def seed_everything(seed):
    """Seed every RNG a training run draws from, and say what that does and does not buy.

    Seeds python's `random`, numpy's global state, and torch on both CPU and every visible
    GPU. `random` matters because scanpy/anndata helpers reach for it; `cuda.manual_seed_all`
    because a multi-GPU run otherwise leaves the device RNGs unseeded.

    This does NOT make a GPU run bit-reproducible, and gpAE deliberately does not pretend
    otherwise: the training loop runs in bfloat16 AMP (`gpae/train/ae_es.py`), where
    reduction order is not fixed, and cuDNN picks algorithms by benchmark. Setting
    `torch.use_deterministic_algorithms(True)` would force slower kernels and still not fix
    AMP. What a fixed seed gives you is a run that is statistically reproducible -- the
    published 5-seed spreads (seeds 42, 1, 2, 3, 4) are the honest measure of that.

    Returns the seed actually applied, so callers can log it.
    """
    seed = 0 if seed is None else int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def _stable_seed(*parts, base=0):
    s = "||".join(map(str, parts))
    h = int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)
    return int(base + (h % 10007))


def _write_group_table(prefix: str, ct_name: str, pert_name: str,
                       delta_: np.ndarray, t: np.ndarray, df: np.ndarray,
                       p: np.ndarray, q: np.ndarray, n_pos_eff: int, n_ctrl: int,
                       iter_dir, genes_arr):
    order = np.argsort(-np.abs(t))
    _safe_ct = ct_name.replace("/", "-")
    _safe_pert = pert_name.replace("/", "-")
    out_path = os.path.join(iter_dir, f"meanstd_{prefix}_{_safe_ct}__{_safe_pert}.csv")
    with open(out_path, "w") as f:
        f.write("gene,delta,t,df,pval,qval,n_pos_eff,n_ctrl\n")
        for j in order:
            f.write(f"{genes_arr[j]},{delta_[j]:.6f},{t[j]:.6f},{df[j]:.2f},{p[j]:.3e},{q[j]:.3e},{n_pos_eff},{n_ctrl}\n")
