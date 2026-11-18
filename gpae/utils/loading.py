"""Rebuild a trained model from a checkpoint, and load the cells a run kept.

A checkpoint stores weights, not architecture, so loading one means reconstructing the
model with exactly the hyperparameters it was trained under. Doing that by hand means
reading the experiment YAML and matching a dozen constructor arguments -- easy to get
subtly wrong, and the failure is a shape mismatch at best or silently wrong output at
worst. `load_model` does it from the config the run used.

`load_and_filter_data` is the data-side counterpart: the experiment's h5ad, reduced to the
cohort a gpAE run keeps (the per-(cell type, perturbation) pair filter), so that whatever is
encoded or reconstructed afterwards lines up with what was trained.
"""

import os

import torch

__all__ = ["load_model", "load_and_filter_data"]


def load_model(checkpoint, cfg, n_genes, device="cpu"):
    """Rebuild the trained model a checkpoint came from.

    Parameters
    ----------
    checkpoint : str or dict
        Path to a ``.pt`` written by `gpAE train` / `train_unweighted.py`, or the already
        loaded dict.
    cfg : mapping
        The experiment config for that run -- the YAML `gpAE init` generated, loaded with
        `yaml.safe_load`, or the Hydra `DictConfig`. Only ``model`` and ``train_params``
        are read.
    n_genes : int
        Number of genes the model was trained on (``adata.n_vars``). Not stored in the
        checkpoint, so it must be supplied.
    device : str or torch.device

    Returns
    -------
    (model, ckpt)
        `model` is in eval mode. `ckpt` is the raw dict, which carries ``lib_mean`` /
        ``lib_std`` when the run used library-size conditioning -- pass those to
        :func:`standardize_log_lib` before calling ``model.decode``. A hurdle-CRPS model keeps
        the config's ``train_params.reconstruction`` (``'sample'`` in every generated config) as
        its ``recon_strategy``, so pass ``recon_strategy="median"`` to ``decode`` for a
        deterministic readout.

    Examples
    --------
    >>> import os, yaml, torch, anndata as ad
    >>> cfg = yaml.safe_load(open("conf/experiment/my_experiment.yaml"))
    >>> data = ad.read_h5ad(os.path.join(cfg["data"]["processed_dir"],
    ...                                  cfg["data"]["processed_file_name"]), backed="r")
    >>> lat = ad.read_h5ad(".../encoded_cells_my_experiment__all_iter1.h5ad")
    >>> model, ckpt = load_model(".../finetuned_model.pt", cfg, n_genes=data.n_vars)
    >>> x = model.decode(torch.tensor(lat.X), log_lib=torch.zeros(lat.n_obs),
    ...                  recon_strategy="median")
    """
    if isinstance(checkpoint, (str, bytes)) or hasattr(checkpoint, "__fspath__"):
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    else:
        ckpt = checkpoint

    def _get(d, key, default=None):
        if hasattr(d, "get"):
            return d.get(key, default)
        return getattr(d, key, default)

    m = _get(cfg, "model", {}) or {}
    tp = _get(cfg, "train_params", {}) or {}
    backbone = str(_get(m, "backbone", "hurdle_crps"))
    latent_dim = int(_get(m, "latent_dim"))
    hidden = list(_get(m, "hidden_units"))
    dropout = _get(m, "dropout", 0)

    if backbone == "nb_vae":
        from gpae.models.nb_vae import NBVAE
        model = NBVAE(
            input_dim=n_genes, latent_dim=latent_dim, hidden_units=hidden,
            n_layers=int(_get(m, "n_layers", 2)),
            beta_kl=float(_get(m, "beta_kl", 1.0)),
            dropout=dropout,
            likelihood=str(_get(m, "likelihood", "nb")),
            dispersion=str(_get(m, "dispersion", "gene")),
            kl_warmup_iters=int(_get(m, "kl_warmup_iters", 0)),
        )
    elif _get(tp, "quantiles", None) is not None or _get(tp, "quantile_depth", None):
        from gpae.models.ae import AutoEncoder
        from gpae.utils.utils import resolve_quantiles
        # resolve_quantiles uses getattr, so a plain dict from yaml.safe_load needs
        # wrapping; a Hydra DictConfig already works.
        _tp = tp if hasattr(tp, "quantile_depth") or hasattr(tp, "quantiles") else \
            type("_TP", (), dict(tp))()
        model = AutoEncoder(
            input_dim=n_genes, latent_dim=latent_dim, hidden_units=hidden,
            quantiles=resolve_quantiles(_tp),
            recon_strategy=str(_get(tp, "reconstruction", "sample")),
            beta=_get(m, "beta", 0.01), dropout=dropout,
            lib_size_conditioning=bool(_get(m, "lib_size_conditioning", False)),
        )
    else:
        from gpae.models.mse_ae import MSEAutoEncoder
        model = MSEAutoEncoder(
            input_dim=n_genes, latent_dim=latent_dim, hidden_units=hidden,
            beta=_get(m, "beta", 0.01), dropout=dropout,
        )

    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt


def load_and_filter_data(cfg):
    """Load an experiment's h5ad, reduced to the cohort a gpAE run keeps.

    The rule of train_gpae.py / train_unweighted.py: with ``use_all_as_train`` every cell counts
    as 'train' (and without a ``train_split`` column every cell is 'train'); keep the cells of
    ``cell_types_of_interest``, then the controls plus every cell whose OWN (cell type,
    perturbation) pair has at least ``probe.min_cells_per_ctpert`` training cells, then
    ``features`` if it is not 'all'. Cells stay in file order; ``.layers`` (e.g. the raw
    counts NB-VAE encodes) are kept. Prints the per-pair filter summary.

    ``cfg`` is the experiment's composed Hydra config (``DictConfig``). Read: ``data.processed_dir``,
    ``data.processed_file_name``, ``data.perturbation_column``, ``cell_type_column``,
    ``control_condition``, ``use_all_as_train``, ``cell_types_of_interest``,
    ``perturbations_of_interest``, ``probe.min_cells_per_ctpert``, ``features``.

    gpae.scripts.reconstruct imports it as ``_load_and_filter_data``. It is public so that other
    code, such as the final-model encode, builds the same cohort without importing a script
    module's private helper.
    """
    import scanpy as sc

    data_path = os.path.abspath(
        os.path.join(cfg.data.processed_dir, cfg.data.processed_file_name)
    )
    print(f"Loading original data from: {data_path}")
    adata = sc.read_h5ad(data_path)

    ct_col = cfg.cell_type_column
    pert_col = getattr(cfg.data, "perturbation_column", "perturbation")
    ctrl_cond = getattr(cfg, "control_condition", "control")

    # Handle use_all_as_train
    _use_all_as_train = bool(getattr(cfg, "use_all_as_train", False))
    if "train_split" not in adata.obs.columns:
        print("[reconstruct] 'train_split' not found — treating all as 'train'")
        adata.obs["train_split"] = "train"
    elif _use_all_as_train:
        n_overridden = int((adata.obs["train_split"] != "train").sum())
        if n_overridden > 0:
            print(f"[reconstruct] use_all_as_train=True — overriding {n_overridden} cells → 'train'")
            adata.obs["train_split"] = "train"

    # Filter cell types
    adata = adata[adata.obs[ct_col].isin(cfg.cell_types_of_interest)].copy()
    print(f"Cells after CT filter: {adata.n_obs}")

    # Perturbation discovery
    if getattr(cfg, "perturbations_of_interest", None) is not None:
        poi = list(cfg.perturbations_of_interest)
    else:
        poi = [p for p in adata.obs[pert_col].unique() if p != ctrl_cond]
        print(f"[reconstruct] auto-discovered {len(poi)} perturbations")

    # Filter: drop ct×pert pairs with too few train cells (match pipeline)
    min_cells_ctpert = int(getattr(cfg.probe, "min_cells_per_ctpert", 75))
    # Keep only (cell_type, perturbation) PAIRS that clear the threshold, the rule of
    # train_gpae.py: a perturbation keeps its cells only in the cell types where its pair
    # passes, so this cohort is the one the trainers use. Controls always survive.
    _train_obs = adata.obs[adata.obs["train_split"] == "train"]
    _valid_ctpert, _poi_any = set(), set()
    for _p in poi:
        for _ct in list(cfg.cell_types_of_interest):
            _n = int(((_train_obs[ct_col] == _ct) & (_train_obs[pert_col] == _p)).sum())
            if _n >= min_cells_ctpert:
                _valid_ctpert.add((_ct, _p))
                _poi_any.add(_p)
    _n_excl = len(poi) - len(_poi_any)
    print(f"[reconstruct] min_cells_per_ctpert={min_cells_ctpert} (per-PAIR filter): "
          f"{len(_poi_any)} perts with >=1 valid CT, {_n_excl} fully excluded, "
          f"{len(_valid_ctpert)} valid (ct,pert) pairs")
    poi = sorted(_poi_any)
    # ---- end filter ----

    # control cells + cells whose OWN (ct, pert) pair passed
    _valid_keys = set(f"{_c}|||{_p}" for _c, _p in _valid_ctpert)
    _keys = adata.obs[ct_col].astype(str) + "|||" + adata.obs[pert_col].astype(str)
    subset_mask = (adata.obs[pert_col] == ctrl_cond) | _keys.isin(_valid_keys)
    adata = adata[subset_mask].copy()

    features = getattr(cfg, "features", "all")
    if features != "all":
        adata = adata[:, features]

    print(f"Final dataset: {adata.n_obs} cells × {adata.n_vars} genes")
    return adata
