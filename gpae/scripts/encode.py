"""Encode the cells of a trained run with its checkpoint -- `gpAE encode`.

Optional: `gpAE train` already writes the latent of every cell, with its pseudo-posterior
(<paths.output_dir>/probe_loop_<run>/stats/iter_<N>/encoded_cells_<task_name>__all_iter<N>.h5ad).

Composes conf/train_AE.yaml with the experiment, rebuilds the model (hurdle-CRPS or NB-VAE) and
loads the checkpoint: `checkpoint=` (`gpAE encode --checkpoint`), or else the one
gpae.utils.checkpoints.find_checkpoint discovers under <paths.output_dir>, the highest
probe_loop_<run>/stats/iter_<N> checkpoint first. It encodes the run's cohort (the trainers'
per-(cell type, perturbation) pair filter) in one batch and writes two files into the DATA
directory, data.processed_dir, with <file> = data.processed_file_name:

    <file>_<task_name>_sample_quantiles_latent.h5ad       the latent, cells x latent dims
    <file>_<task_name>_sample_quantiles_orig_recon.h5ad   every cell twice, original and
                                                          reconstructed (obs['status'])

It also creates empty plots/, stats/ and cache/ directories under <paths.output_dir>/run_<run>/.
An error is printed with its traceback but does not change the exit status, so check the output.
"""
import hydra
from omegaconf import DictConfig
import scanpy as sc
import traceback
import os
import numpy as np
import torch
import random
from pathlib import Path
import anndata as ad    

from gpae.models.ae import AutoEncoder
from gpae.train.ae import mse_nonzero
from gpae.utils.utils import resolve_quantiles, extract_log_library_sizes, standardize_log_lib
from gpae.utils.checkpoints import find_checkpoint


@hydra.main(version_base=None, config_path="../conf", config_name="train_AE")
def main(cfg: DictConfig):
    try:
        # -------------------- Set Random Seed --------------------
        if cfg.seed is not None:
            np.random.seed(cfg.seed)
            torch.manual_seed(cfg.seed)
            random.seed(cfg.seed)
        print("task name: ", cfg.task_name)
    # -------------------- Set output directories -------------------
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        output_dir = cfg.paths.output_dir

        if cfg.Modelling.method == 'AE':
            output_dir = output_dir.replace("/modelling/", "/modelling_AE/")
        else:
            raise ValueError(f"Invalid method: {cfg.Modelling.method}")

        # Resolve the checkpoint against the base directory, before the run_N suffix is
        # added -- the pipeline writes under probe_loop_N, not run_N.
        base_output_dir = output_dir
        ckpt_path, ckpt_source = find_checkpoint(
            base_output_dir, cfg.run, explicit=getattr(cfg, "checkpoint", None)
        )
        print(f"Using checkpoint from {ckpt_source}: {ckpt_path}")

        output_dir = os.path.join(output_dir, f"run_{cfg.run}")

        os.makedirs(output_dir, exist_ok=True)
        plots_dir = os.path.join(output_dir, "plots")
        stats_dir = os.path.join(output_dir, "stats")
        cache_dir = os.path.join(output_dir, "cache")
        os.makedirs(plots_dir, exist_ok=True)
        os.makedirs(stats_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)

        # -------------------- Load data --------------------
        data_path = os.path.abspath(os.path.join(cfg.data.processed_dir, cfg.data.processed_file_name))
        print(f"Loading dataset from: {data_path}")
        adata = sc.read_h5ad(data_path)

        adata_ct = adata[adata.obs[cfg.cell_type_column].isin(cfg.cell_types_of_interest)].copy()
        pert_col = getattr(cfg.data, "perturbation_column", "perturbation")
        ctrl_cond = getattr(cfg, "control_condition", "control")
        ct_col = cfg.cell_type_column

        if cfg.perturbations_of_interest is not None:
            poi = list(cfg.perturbations_of_interest)
        else:
            poi = [p for p in adata_ct.obs[pert_col].unique() if p != ctrl_cond]
            print(f"[encode_AE] auto-discovered {len(poi)} perturbations from data")

        # ---- Filter: drop ct×pert pairs with too few train cells (match pipeline) ----
        # train_gpae.py fills a missing train_split with "train" for the whole matrix, so a
        # dataset that trained fine has no such column on disk. Mirror that here, or encoding
        # the very model just trained raises KeyError.
        if "train_split" not in adata_ct.obs.columns:
            print("[encode] 'train_split' column not found — treating all cells as 'train'")
            adata_ct.obs["train_split"] = "train"
        min_cells_ctpert = int(getattr(cfg.probe, "min_cells_per_ctpert", 75))
        # Keep only (cell_type, perturbation) PAIRS that clear the threshold, the rule of
        # train_gpae.py: a perturbation keeps its cells only in the cell types where its pair
        # passes, so this cohort is the one the trainers use. Controls always survive.
        _train_obs = adata_ct.obs[adata_ct.obs["train_split"] == "train"]
        _valid_ctpert, _poi_any = set(), set()
        for _p in poi:
            for _ct in list(cfg.cell_types_of_interest):
                _n = int(((_train_obs[ct_col] == _ct) & (_train_obs[pert_col] == _p)).sum())
                if _n >= min_cells_ctpert:
                    _valid_ctpert.add((_ct, _p))
                    _poi_any.add(_p)
        _n_excl = len(poi) - len(_poi_any)
        print(f"[encode] min_cells_per_ctpert={min_cells_ctpert} (per-PAIR filter): "
              f"{len(_poi_any)} perts with >=1 valid CT, {_n_excl} fully excluded, "
              f"{len(_valid_ctpert)} valid (ct,pert) pairs")
        poi = sorted(_poi_any)
        # ---- end filter ----

        # control cells + cells whose OWN (ct, pert) pair passed
        _valid_keys = set(f"{_c}|||{_p}" for _c, _p in _valid_ctpert)
        _keys = adata_ct.obs[ct_col].astype(str) + "|||" + adata_ct.obs[pert_col].astype(str)
        subset_mask = (adata_ct.obs[pert_col] == ctrl_cond) | _keys.isin(_valid_keys)
        pert_adata = adata_ct[subset_mask]

        features = cfg.features
        full_genes = pert_adata.var_names
        if features != 'all':
            pert_adata = pert_adata[:, features]


        # -------------------- Build AE Model (Architecture must match training) --------------------
        if cfg.weighted_features:
            feature_weights = torch.zeros(pert_adata.n_vars)
            feature_weights[pert_adata.var_names.get_indexer(cfg.weighted_features)] = 1 / len(cfg.weighted_features)
        else:
            feature_weights = None

        input_dim = pert_adata.n_vars
        latent_dim = cfg.model.latent_dim
        hidden_units = cfg.model.hidden_units
        beta = cfg.model.beta

        _backbone = str(getattr(cfg.model, "backbone", "hurdle_crps"))
        _counts_layer = str(getattr(cfg.model, "counts_layer", "counts"))

        if _backbone == "nb_vae":
            # NB-VAE encodes RAW COUNTS (scvi.module.VAE applies log1p internally and
            # observes the library from them), so there is no quantile head and no
            # lib-size conditioning to build.
            from gpae.models.nb_vae import NBVAE
            if _counts_layer not in pert_adata.layers:
                raise KeyError(
                    f"backbone=nb_vae needs raw counts in adata.layers['{_counts_layer}']")
            _lib_cond, _lib_col = False, None
            model = NBVAE(
                input_dim=input_dim,
                latent_dim=latent_dim,
                hidden_units=list(hidden_units),
                n_layers=int(getattr(cfg.model, "n_layers", 2)),
                beta_kl=float(getattr(cfg.model, "beta_kl", 1.0)),
                dropout=cfg.model.dropout,
                recon_weights=feature_weights,
                likelihood=str(getattr(cfg.model, "likelihood", "nb")),
                dispersion=str(getattr(cfg.model, "dispersion", "gene")),
                kl_warmup_iters=int(getattr(cfg.model, "kl_warmup_iters", 0)),
            ).to(device)
            print(f"[encode] backbone=nb_vae -> encoding from counts layer '{_counts_layer}'")
        else:
            resolved_quantiles = resolve_quantiles(cfg.train_params)

            _lib_cond = bool(getattr(cfg.model, "lib_size_conditioning", False))
            _lib_col  = getattr(cfg.model, "lib_size_column", None)

            model = AutoEncoder(
                input_dim=input_dim,
                latent_dim=latent_dim,
                hidden_units=hidden_units,
                quantiles=resolved_quantiles,
                recon_strategy=getattr(cfg.train_params, "reconstruction", "sample"),
                beta=beta,
                recon_weights=feature_weights,
                dropout=cfg.model.dropout,
                lib_size_conditioning=_lib_cond,
            ).to(device)

        # -------------------- Load Trained Weights --------------------
        # ckpt_path was resolved above, before output_dir gained its run_N suffix.
        print(f"Loading AE checkpoint from {ckpt_path}")
        # gpAE's own checkpoint (state dict + Python floats). weights_only=False, torch's default
        # before 2.6, loads it the same way on every torch version.
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])

        model.eval()

        # -------------------- Library-size conditioning --------------------
        log_lib_tensor = None
        if _lib_cond:
            log_lib_raw = extract_log_library_sizes(pert_adata, column=_lib_col)
            _lm = ckpt.get("lib_mean")
            _ls = ckpt.get("lib_std")
            log_lib_std, _, _ = standardize_log_lib(log_lib_raw, _lm, _ls)
            log_lib_tensor = torch.tensor(log_lib_std, dtype=torch.float32, device=device)
            print(f"[encode_AE] lib-size conditioning active (mean={_lm}, std={_ls})")

        # -------------------- Encode Cells --------------------
        X_full = pert_adata.layers[_counts_layer] if _backbone == "nb_vae" else pert_adata.X
        if hasattr(X_full, "toarray"):
            X_full = X_full.toarray()
        X_tensor = torch.tensor(X_full, dtype=torch.float32, device=device)

        with torch.no_grad():
            _, _, out = model(X_tensor, log_lib=log_lib_tensor)
            z = out.code
            q_hat = out.q_hat
            pi0 = out.pi0
            recon_t = out.recon
            mask = out.mask.squeeze(0)

            n_upw = int((mask > 0.5).sum())
            print(f"genes with weight > 1: {n_upw} / {mask.numel()}")

        # Metrics BEFORE converting to numpy
        nz_mse = mse_nonzero(X_tensor, recon_t).item()
        print(f"Non-zero MSE: {nz_mse:.6f}")

        # To numpy
        latent_codes = z.cpu().numpy()
        recon        = recon_t.cpu().numpy()

        print(f"Encoded shape: {latent_codes.shape}")
        print(f"Reconstructed shape: {recon.shape}")

        # -------------------- Create AnnData for encoded cells --------------------
        # We store the latent dimension as X, plus obs from the original adata
        encoded_adata = sc.AnnData(
            X=latent_codes,
            obs=pert_adata.obs.copy(),  # copy metadata from original
            var=None  # Typically you'd have 1 var per latent dimension or store them in var_names
        )
        # Optionally name the variables in encoded_adata
        encoded_adata.var_names = [f"latent_{i}" for i in range(latent_dim)]

        # Save the new AnnData
        save_filename = f"{cfg.data.processed_file_name}_{cfg.task_name}_sample_quantiles_latent.h5ad"
        save_path = os.path.join(cfg.data.processed_dir, save_filename)
        encoded_adata.write(save_path)
        print(f"Saved encoded AnnData to {save_path}")

        # -------------------- Reconstruct Cells --------------------
        original_adata = pert_adata.copy()
        original_adata.obs["status"] = "original"

        recon_adata = pert_adata.copy()
        recon_adata.X = recon
        recon_adata.obs["status"] = "reconstructed"

        # Concatenate the two AnnData objects so that each cell appears twice
        combined_adata = ad.concat([original_adata, recon_adata], join="outer", label="status", keys=["original", "reconstructed"])
        combined_save_path = os.path.join(cfg.data.processed_dir, f"{cfg.data.processed_file_name}_{cfg.task_name}_sample_quantiles_orig_recon.h5ad")
        combined_adata.write_h5ad(combined_save_path)
        print(f"Saved combined AnnData with original and reconstructed cells to {combined_save_path}")

    except Exception as e:
        tb = traceback.format_exc()
        print(f"An error occurred: {tb}")

    finally:
        print("W&B run finished.")

if __name__ == "__main__":
    main()
