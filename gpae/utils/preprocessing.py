"""Input preparation for the gpAE pipeline.

The pipeline reads one derived column that is not present in a raw h5ad: ``umi_rank_z``, the
within-perturbation z-scored rank of each cell's guide UMI count (the guide score u). It
enters in two places:

* The Welch tests that set the gene weights before training weight each guide-labelled cell by
  ``sigmoid((u - median(u)) / sd(u))``, with the median and standard deviation taken over the
  training cells; controls get weight 1.
* With ``probe.clf_tau != 0`` (the optional guide prior, off in both recipes), the
  pseudo-posteriors become ``sigmoid(logit + tau * u)``. It never enters the nnNU classifiers'
  own training.

When the column is missing and ``probe.clf_tau == 0.0``, the pipeline fills it with zeros, so
every guide-labelled cell gets the same weight in the Welch tests. This is how to run a
dataset without per-cell guide UMI counts. At ``clf_tau != 0`` a missing column is an error.
"""

import numpy as np
from scipy.stats import rankdata, zscore


def add_umi_rank_z(adata, pert_col="gene_target", umi_col="guide_umi_top"):
    """Within-perturbation z-scored rank of the guide UMI count, one value per cell.

    Ranks are computed separately within each level of ``pert_col`` (so the value is
    relative to a cell's own perturbation, not the dataset), tied values share the mean
    rank, and the ranks are then z-scored. A perturbation with a single cell gets 0.

    Parameters
    ----------
    adata : AnnData
        Must carry ``pert_col`` and ``umi_col`` in ``.obs``.
    pert_col : str
        Perturbation label column (default ``gene_target``).
    umi_col : str
        Per-cell guide UMI count column (default ``guide_umi_top``).

    Returns
    -------
    np.ndarray, float32, shape (n_obs,)
        Assign to ``adata.obs["umi_rank_z"]`` (the pipeline's default ``u_column``).

    Notes
    -----
    A perturbation whose cells all share one UMI value has zero rank variance, and
    ``zscore`` returns NaN for it. The NaN is kept on purpose. Replacing it would change
    every run that reads the column (the Welch cell weights at any ``clf_tau``, the guide
    prior at ``clf_tau != 0``).
    """
    ranks = np.zeros(adata.n_obs, dtype=np.float32)
    for pert in adata.obs[pert_col].unique():
        mask = (adata.obs[pert_col] == pert).values
        vals = adata.obs.loc[mask, umi_col].values.astype(np.float32)
        r = rankdata(vals, method="average")
        if len(r) > 1:
            r = zscore(r).astype(np.float32)
        else:
            r = np.zeros_like(r, dtype=np.float32)
        ranks[mask] = r
    return ranks
