"""
Train an unweighted AE (no gene weights, no iterative pipeline).

Produces latent h5ad + reconstructed h5ad ready for the benchmark scripts in the
companion reproducibility repo. Uses the same Hydra experiment configs as the
iterative pipeline, so model architecture and data loading are consistent.

Usage (via the CLI -- this is the supported entry point):
    gpAE train --unweighted --experiment my_experiment

    # Custom output directory and training iterations (Hydra overrides pass through):
    gpAE train --unweighted --experiment my_experiment \
        unweighted.output_dir=/path/to/output \
        unweighted.n_iters=1000

Outputs (in output_dir):
    ae_model_unweighted.pt                          -- checkpoint
    encoded_cells_{task_name}_unweighted.h5ad       -- latent codes
    reconstructed_{task_name}_unweighted.h5ad       -- reconstructed GEX

These can be fed directly to benchmark_methods.py:
    methods=[{name: unweighted,
              latent_h5ad: .../encoded_cells_..._unweighted.h5ad,
              recon_h5ad: .../reconstructed_..._unweighted.h5ad}]
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hydra
from omegaconf import DictConfig, OmegaConf
import scanpy as sc
import numpy as np
import torch
import time
import gc
from pathlib import Path
import pandas as pd
import anndata as ad

from gpae.models.ae import AutoEncoder
from gpae.utils.loaders import AELoader
from gpae.train.ae_es import train_amp as AE_train
from gpae.utils.utils import (_encode_batched, resolve_quantiles, reconstruct_nb_lognorm,
                             extract_log_library_sizes, standardize_log_lib,
                             seed_everything)


def _reconstruct_batched(model, X_sparse, device, batch=2048,
                         recon_strategy="median"):
    """Reconstruct gene expression batch-by-batch (hurdle-CRPS backbone)."""
    orig_strategy = model.recon_strategy
    model.recon_strategy = recon_strategy
    model.eval()

    recon_list = []
    with torch.no_grad():
        for s in range(0, X_sparse.shape[0], batch):
            chunk = X_sparse[s:s + batch]
            xb = torch.from_numpy(
                chunk.toarray().astype(np.float32) if hasattr(chunk, "toarray")
                else np.asarray(chunk, dtype=np.float32)
            ).to(device, non_blocking=True)

            z = model.encode(xb)
            q_hat = model.decode_quantiles(z)
            logit0 = model.dec_zero(z)
            pi0 = torch.sigmoid(logit0)
            recon = model._reconstruct_from_hurdle_quantiles(q_hat, pi0=pi0)
            recon_list.append(recon.cpu())

    model.recon_strategy = orig_strategy
    return torch.cat(recon_list, dim=0).numpy()


# NB-VAE reconstruction (px.mean -> normalize_total(1e4)+log1p) is the shared
# `reconstruct_nb_lognorm` in src/utils/utils.py (also used by reconstruct.py).


@hydra.main(version_base=None, config_path="../conf",
            config_name="train_pipeline")
def main(cfg: DictConfig):
    t0 = time.time()
    # seeds random/numpy/torch-CPU/torch-CUDA; see the docstring for what a fixed
    # seed does and does not guarantee under bfloat16 AMP.
    _seed = seed_everything(cfg.get('seed', None))
    print(f"[unweighted] seed: {_seed}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[unweighted] device: {device}")

    # ---- Output dir ----
    unw_cfg = cfg.get("unweighted", {})
    output_dir = unw_cfg.get("output_dir", None)
    if output_dir is None:
        output_dir = os.path.join(
            cfg.paths.root_dir, "results", cfg.task_name, "unweighted_ae")
    os.makedirs(output_dir, exist_ok=True)
    print(f"[unweighted] output: {output_dir}")

    n_iters = int(unw_cfg.get("n_iters",
                               getattr(cfg.train_params, "init_ae_iters", 500)))
    recon_strategy = str(unw_cfg.get("recon_strategy", "median"))
    # Optional FIXED gene-weight vector (.npy, shape (n_genes,)). Default None keeps this script
    # exactly unweighted. It exists so the weighting channel can be isolated: the same
    # single-segment run -- no iterative loop, no Gini sampling boosts, no classifier -- can be
    # given all-ones, the pipeline's own Hill weights, an ORACLE vector (the truly affected genes
    # on simulated data), or a shuffled vector at matched total mass. Everything but the weight
    # vector is then held fixed, which the iterative-vs-unweighted comparison cannot do.
    recon_weights_path = unw_cfg.get("recon_weights_path", None)
    # GEX reconstruction is only needed for reconstruction-fidelity benchmarks
    # (Wasserstein/ICC/Mantel). It is the heaviest memory step; skip it when only the
    # latent is needed (latent-distance / permutation / classifier-gap benchmarks).
    _do_recon = bool(unw_cfg.get("reconstruct", True))

    # ---- Load data ----
    data_path = os.path.abspath(
        os.path.join(cfg.data.processed_dir, cfg.data.processed_file_name))
    print(f"[unweighted] loading: {data_path}")
    adata = sc.read_h5ad(data_path)

    pert_col = getattr(cfg.data, "perturbation_column", "perturbation")
    ctrl_cond = getattr(cfg, "control_condition", "control")
    ct_col = cfg.cell_type_column

    adata_ct = adata[adata.obs[ct_col].isin(cfg.cell_types_of_interest)]

    _use_all_as_train = bool(cfg.get("use_all_as_train", False))
    if "train_split" not in adata_ct.obs.columns:
        adata_ct.obs["train_split"] = "train"
    elif _use_all_as_train:
        adata_ct = adata_ct.copy()
        adata_ct.obs["train_split"] = "train"

    if cfg.perturbations_of_interest is None:
        poi = [p for p in adata_ct.obs[pert_col].unique() if p != ctrl_cond]
    else:
        poi = list(cfg.perturbations_of_interest)

    # ---- Filter: drop perturbations with too few train cells ----
    _probe = cfg.get("probe", {})
    min_cells_ctpert = int(cfg.get("min_cells_per_ctpert",
                            getattr(_probe, "min_cells_per_ctpert", 75)))
    # ---- Filter: keep only (cell_type, perturbation) PAIRS with enough train cells ----
    # This used to keep a perturbation if it passed in ANY cell type, and then kept its cells in
    # EVERY cell type (an inner-loop `break`). That is what made the methods train on different
    # cohorts -- gpAE on 5,293 pairs, this path on 5,936 -- which is the exact confound the
    # harmonized campaign exists to remove. The rule is now identical to train_gpae.py:135-166:
    # a cell survives only if ITS OWN (ct, pert) pair clears the threshold. Controls always survive.
    _train_obs = adata_ct.obs[adata_ct.obs["train_split"] == "train"]
    _valid_ctpert, _poi_any, _filter_lines = set(), set(), []
    for _p in poi:
        for _ct in list(cfg.cell_types_of_interest):
            _n = int(((_train_obs[ct_col] == _ct) & (_train_obs[pert_col] == _p)).sum())
            _tag = "KEEP" if _n >= min_cells_ctpert else "EXCL"
            _filter_lines.append(f"{_tag}\t{_ct}\t{_p}\t{_n}")
            if _n >= min_cells_ctpert:
                _valid_ctpert.add((_ct, _p))
                _poi_any.add(_p)
    _n_excl = len(poi) - len(_poi_any)
    print(f"[unweighted] min_cells_per_ctpert={min_cells_ctpert} (per-PAIR filter): "
          f"{len(_poi_any)} perts with >=1 valid CT, {_n_excl} fully excluded, "
          f"{len(_valid_ctpert)} valid (ct,pert) pairs")
    try:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "ctpert_cell_filter.txt"), "w") as _fh:
            _fh.write(f"min_cells_per_ctpert = {min_cells_ctpert} (per-PAIR filter)\n\n")
            _fh.write("status\tct\tpert\tn_train_cells\n")
            _fh.write("\n".join(_filter_lines) + "\n")
    except Exception as _e:
        print(f"[unweighted] could not write the filter audit trail: {_e}")
    poi = sorted(_poi_any)
    # ---- end filter ----

    # Subset: control cells + cells whose own (ct, pert) pair passed
    _obs = adata_ct.obs
    _valid_keys = set(f"{_c}|||{_p}" for _c, _p in _valid_ctpert)
    _keys = _obs[ct_col].astype(str) + "|||" + _obs[pert_col].astype(str)
    subset_mask = (_obs[pert_col] == ctrl_cond) | _keys.isin(_valid_keys)
    pert_adata = adata_ct[subset_mask]

    features = cfg.features
    if features != "all":
        pert_adata = pert_adata[:, features]

    train_adata = pert_adata[pert_adata.obs["train_split"] == "train"]
    val_adata = (train_adata if _use_all_as_train
                 else pert_adata[pert_adata.obs["train_split"] == "val"])

    print(f"[unweighted] {train_adata.n_obs} train, {val_adata.n_obs} val, "
          f"{train_adata.n_vars} genes")

    # ---- Build model (no gene weights unless unweighted.recon_weights_path is set) ----
    _backbone = str(getattr(cfg.model, "backbone", "hurdle_crps"))
    _counts_layer = "counts" if _backbone == "nb_vae" else None
    resolved_quantiles = resolve_quantiles(cfg.train_params)

    _recon_w = None
    _per_cat_w = False            # True once a (C, G) file is loaded; see below
    _cat_names_expected = None    # its sidecar row labels, verified against the loader
    if recon_weights_path is not None:
        _w = np.load(recon_weights_path).astype(np.float32)
        # (G,) = one vector shared by every cell. (C, G) = one row per (CT x pert) category,
        # gathered per cell -- needed for the per-pair ORACLE, where each cell must be weighted by
        # its OWN arm's true genes rather than the union across arms. Both are POSITIONAL on the
        # gene axis, so a length mismatch would silently weight the wrong genes: fail instead.
        if _w.ndim == 1:
            _w = _w.ravel()
        elif _w.ndim != 2:
            raise ValueError(
                f"recon_weights_path {recon_weights_path} has shape {_w.shape}; expected (G,) or (C, G)")
        if _w.shape[-1] != train_adata.n_vars:
            raise ValueError(
                f"recon_weights_path {recon_weights_path} has {_w.shape[-1]} genes but the "
                f"training data has {train_adata.n_vars}")
        # A (C, G) matrix is addressed by the loader's integer category code, and those codes come
        # from np.unique() over "{cell_type}|{perturbation}" -- an ordering that is implicit and
        # easy to get wrong. A row permutation would not fail; it would weight every cell by
        # ANOTHER arm's genes -- an anti-oracle that still looks like it ran. So a 2-D file must
        # ship its row labels in a sidecar, checked against the loader below.
        if _w.ndim == 2:
            _per_cat_w = True
            _sidecar = os.path.splitext(recon_weights_path)[0] + "_cats.txt"
            if not os.path.exists(_sidecar):
                raise FileNotFoundError(
                    f"a (C, G) weight matrix requires a sidecar {_sidecar} listing its rows as "
                    f"'<cell_type>|<perturbation>', one per line, in row order. Without it the "
                    f"row-to-category mapping cannot be verified, and a silent permutation would "
                    f"weight every cell by the wrong arm's genes.")
            with open(_sidecar) as _fh:
                _cat_names_expected = [ln.rstrip("\n") for ln in _fh if ln.strip()]
            if len(_cat_names_expected) != _w.shape[0]:
                raise ValueError(
                    f"{_sidecar} lists {len(_cat_names_expected)} categories but "
                    f"{recon_weights_path} has {_w.shape[0]} rows")
        if not np.isfinite(_w).all():
            raise ValueError(f"recon_weights_path {recon_weights_path} contains non-finite values")
        _recon_w = torch.from_numpy(_w)
        if _per_cat_w:
            _per_row = (_w > 1.0 + 1e-6).sum(axis=1)
            print(f"[unweighted] FIXED per-category gene weights from {recon_weights_path}: "
                  f"{_w.shape[0]} categories x {_w.shape[1]} genes, "
                  f"{_per_row.mean():.1f} genes above 1.0 per category "
                  f"(min {int(_per_row.min())}, max {int(_per_row.max())}), "
                  f"min={_w.min():.4f} max={_w.max():.4f}")
        else:
            print(f"[unweighted] FIXED gene weights from {recon_weights_path}: "
                  f"{int((_w > 1.0 + 1e-6).sum())} genes above 1.0, min={_w.min():.4f} "
                  f"max={_w.max():.4f} total_excess={float((_w - 1.0).clip(0).sum()):.1f}")

    # ---- Library-size conditioning (hurdle only; NB-VAE uses the observed library) ----
    # Mirrors train_gpae.py so the unweighted baseline matches the iterative
    # model's decoder (without this, the unweighted AE is non-libcond -> confounds the
    # unweighted-vs-iterative comparison and the decoder mismatches the iter checkpoint).
    _lib_cond = bool(getattr(cfg.model, "lib_size_conditioning", False)) and _backbone != "nb_vae"
    _lib_col = getattr(cfg.model, "lib_size_column", None)
    _lib_mean = _lib_std = None
    _train_log_lib = _val_log_lib = None
    if _lib_cond:
        _train_log_lib, _lib_mean, _lib_std = standardize_log_lib(
            extract_log_library_sizes(train_adata, column=_lib_col))
        if val_adata is train_adata:
            _val_log_lib = _train_log_lib
        else:
            _val_log_lib, _, _ = standardize_log_lib(
                extract_log_library_sizes(val_adata, column=_lib_col), _lib_mean, _lib_std)
        print(f"[unweighted] lib-size conditioning ON: mean={_lib_mean:.3f}, std={_lib_std:.3f}")

    if _backbone == "nb_vae":
        from gpae.models.nb_vae import NBVAE
        model = NBVAE(
            input_dim=train_adata.n_vars,
            latent_dim=cfg.model.latent_dim,
            hidden_units=cfg.model.hidden_units,
            n_layers=int(getattr(cfg.model, "n_layers", 2)),
            beta_kl=float(getattr(cfg.model, "beta_kl", 1.0)),
            dropout=cfg.model.dropout,
            recon_weights=_recon_w,                 # None ⇒ UNWEIGHTED ≡ scVI's generative objective
            likelihood=str(getattr(cfg.model, "likelihood", "nb")),
            dispersion=str(getattr(cfg.model, "dispersion", "gene")),
            kl_warmup_iters=int(getattr(cfg.model, "kl_warmup_iters", 0)),
        ).to(device)
    else:
        model = AutoEncoder(
            input_dim=train_adata.n_vars,
            latent_dim=cfg.model.latent_dim,
            hidden_units=cfg.model.hidden_units,
            quantiles=resolved_quantiles,
            recon_strategy=getattr(cfg.train_params, "reconstruction", "sample"),
            beta=cfg.model.beta,
            recon_weights=_recon_w,                 # None ⇒ unweighted (the default)
            dropout=cfg.model.dropout,
            lib_size_conditioning=_lib_cond,
        ).to(device)
    print(f"[unweighted] backbone={_backbone}, "
          f"model: {sum(p.numel() for p in model.parameters()):,} params")

    # ---- Data loaders (no boosts, no weights) ----
    # emit_categories only when the weights are (C, G): the model then gathers each cell's own
    # category row. With (G,) weights or none, the loader yields its usual 2-tuple and nothing
    # about this path changes.
    train_loader = AELoader(
        train_adata, batch_size=cfg.batch_size,
        ct_key=ct_col, pert_key=pert_col,
        base_sampling="proportion", boosts=None,
        log_lib=_train_log_lib, counts_layer=_counts_layer,
        emit_categories=_per_cat_w,
    )
    val_loader = train_loader if val_adata is train_adata else AELoader(
        val_adata, batch_size=cfg.batch_size,
        ct_key=ct_col, pert_key=pert_col,
        base_sampling="proportion", boosts=None,
        log_lib=_val_log_lib, counts_layer=_counts_layer,
        emit_categories=_per_cat_w,
    )

    if _per_cat_w:
        # The row order must be the loader's category order EXACTLY. This is the check the
        # sidecar exists for -- a mismatch here is the difference between an oracle and an
        # anti-oracle, and neither would raise on its own.
        if list(train_loader.cat_names) != list(_cat_names_expected):
            _exp, _got = list(_cat_names_expected), list(train_loader.cat_names)
            _diff = next((i for i, (a, b) in enumerate(zip(_exp, _got)) if a != b), min(len(_exp), len(_got)))
            raise ValueError(
                f"per-category weight rows do not match the loader's categories: "
                f"{len(_exp)} rows vs {len(_got)} categories, first difference at index {_diff} "
                f"({_exp[_diff] if _diff < len(_exp) else '<none>'!r} vs "
                f"{_got[_diff] if _diff < len(_got) else '<none>'!r}). Rebuild the weight matrix "
                f"against THIS training cohort -- the per-(ct, pert) cell filter changes which "
                f"categories survive.")
        if val_loader is not train_loader and list(val_loader.cat_names) != list(_cat_names_expected):
            raise ValueError(
                "per-category weights are addressed by the TRAIN loader's category codes, but the "
                "validation loader has a different category set, so validation batches would be "
                "weighted by the wrong rows. Use use_all_as_train: true, or supply weights built "
                "for both cohorts.")
        print(f"[unweighted] per-category weights verified against {train_loader.n_cats} "
              f"loader categories")

    # ---- Train ----
    ae_lr = getattr(cfg.optimizer, "lr", 1e-3)
    ae_betas = getattr(cfg.optimizer, "betas", (0.9, 0.999))
    optimizer = torch.optim.Adam(model.parameters(), lr=ae_lr, betas=ae_betas)

    logger = hydra.utils.instantiate(cfg.logger)

    print(f"[unweighted] training for {n_iters} iterations...")
    AE_train(
        outdir=Path(output_dir), model=model, optimizer=optimizer,
        trainloader=train_loader, logger=logger,
        n_iters=n_iters,
        eval_freq=getattr(cfg.train_params, "eval_freq", 200),
        logs_freq=getattr(cfg.train_params, "logs_freq", 100),
        cache_freq=getattr(cfg.train_params, "cache_freq", 500),
        logs_freq_heavy=getattr(cfg.train_params, "logs_freq_heavy", 100),
        restore_path=None, validloader=val_loader,
        scheduler=None, device=device, tag="AE_UNWEIGHTED",
    )

    # ---- Save checkpoint ----
    ckpt_path = os.path.join(output_dir, "ae_model_unweighted.pt")
    torch.save({"model_state": model.state_dict(),
                "lib_mean": _lib_mean, "lib_std": _lib_std}, ckpt_path)
    print(f"[unweighted] checkpoint: {ckpt_path}")

    del train_loader, val_loader, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    # ---- Encode latents ----
    print("[unweighted] encoding latents...")
    # Use all cells from pert_adata (the full CT-filtered perturbation subset)
    _enc_src = pert_adata.layers[_counts_layer] if _counts_layer else pert_adata.X
    Z_all = _encode_batched(model, _enc_src, device)

    obs_enc = pert_adata.obs.copy()
    obs_enc["posterior"] = np.float32(0.0)
    var_enc = pd.DataFrame(index=[f"LD{i+1}" for i in range(Z_all.shape[1])])
    enc_adata = sc.AnnData(X=Z_all, obs=obs_enc, var=var_enc)
    enc_adata.uns["probe"] = {"scheme": ("unweighted AE (no gene weights)" if _recon_w is None
                                          else f"fixed gene weights from {recon_weights_path}"),
                               "outer_idx": 0}

    latent_path = os.path.join(
        output_dir, f"encoded_cells_{cfg.task_name}_unweighted.h5ad")
    enc_adata.write(latent_path)
    print(f"[unweighted] latent h5ad: {latent_path} "
          f"({enc_adata.n_obs} cells, {enc_adata.n_vars} dims)")

    # ---- Reconstruct gene expression (optional — heaviest memory step) ----
    recon_path = None
    if _do_recon and _lib_cond:
        print("[unweighted] reconstruct=True but lib_size_conditioning=True (hurdle): the inline "
              "recon path does not pass log_lib and would mismatch the libcond decoder. SKIPPING "
              "inline recon — generate it via scripts/reconstruct.py (it passes log_lib).")
    elif _do_recon:
        print(f"[unweighted] reconstructing GEX (strategy={recon_strategy})...")
        # Use the full original adata (CT-filtered) for reconstruction so cell
        # names match original_data in benchmark_methods.py
        orig_adata = adata[adata.obs[ct_col].isin(cfg.cell_types_of_interest)].copy()
        if _backbone == "nb_vae":
            recon_X = reconstruct_nb_lognorm(model, orig_adata.layers[_counts_layer], device)
        else:
            recon_X = _reconstruct_batched(model, orig_adata.X, device,
                                           recon_strategy=recon_strategy)

        recon_adata = ad.AnnData(
            X=recon_X,
            obs=orig_adata.obs.copy(),
            var=orig_adata.var.copy(),
        )
        recon_path = os.path.join(
            output_dir, f"reconstructed_{cfg.task_name}_unweighted.h5ad")
        recon_adata.write_h5ad(recon_path)
        print(f"[unweighted] recon h5ad: {recon_path} "
              f"({recon_adata.n_obs} cells, {recon_adata.n_vars} genes)")
    else:
        print("[unweighted] reconstruct=False — skipping GEX reconstruction "
              "(not needed for latent/permutation/gap benchmarks).")

    elapsed = time.time() - t0
    print(f"\n[unweighted] done in {elapsed:.0f}s")
    print(f"  checkpoint:  {ckpt_path}")
    print(f"  latent h5ad: {latent_path}")
    print(f"  recon h5ad:  {recon_path}")

    if logger:
        import threading
        t = threading.Thread(target=logger.finish, daemon=True)
        t.start()
        t.join(timeout=30)
        if t.is_alive():
            print("W&B finish timed out after 30s — force exiting.")
            os._exit(0)


if __name__ == "__main__":
    main()
