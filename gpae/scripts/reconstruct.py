"""
Reconstruct gene expression from trained AE checkpoints.

Supports two modes:

  1. Pipeline mode (default): Iterates over stages (iter_N) and reads each stage's
     iter_N/finetuned_model.pt where `gpAE train` wrote it with the same experiment and
     overrides, <paths.output_dir>/probe_loop_<run>/stats. With reconstruct.stages empty it
     discovers every iter_N the run actually produced (iter_1 under the default recipe).

     gpAE reconstruct --experiment my_experiment \
         reconstruct.stages='[iter_1]' \
         --recon-strategy median

  2. Standalone mode: Provide an explicit checkpoint path. Useful for
     standalone-trained AEs (the unweighted ablation, an MSE-AE, etc.).

     gpAE reconstruct --experiment my_experiment \
         --checkpoint /path/to/model.pt \
         --stage-name unweighted \
         --recon-strategy median

Each stage is written to reconstruct.output_dir (default
<paths.root_dir>/results/reconstructions/<task_name>) as reconstructed_<task_name>_<stage>.h5ad.
Data filtering (cell types, perturbations, min_cells_per_ctpert, use_all_as_train)
matches the pipeline exactly.

A checkpoint, or a named stage, that resolves to no file is an error: the run exits
non-zero before the data is loaded.
"""

import hydra
from omegaconf import DictConfig, OmegaConf
import scanpy as sc
import os
import numpy as np
import torch
import random
import gc
import anndata as ad

from gpae.models.ae import AutoEncoder
from gpae.models.mse_ae import MSEAutoEncoder
from gpae.utils.utils import (resolve_quantiles, extract_log_library_sizes,
                              standardize_log_lib, reconstruct_nb_lognorm)
# The pipeline's cohort filter is the public gpae.utils.loading.load_and_filter_data. This module
# also exposes it as _load_and_filter_data.
from gpae.utils.loading import load_and_filter_data as _load_and_filter_data


def _reconstruct_batched(model, X_sparse, device, batch=2048,
                         recon_strategy="median", log_lib=None):
    """Reconstruct gene expression batch-by-batch.

    Returns numpy array of reconstructed values (n_cells x n_genes).
    Uses stochastic zero mask (Bernoulli sampling from pi0) to preserve
    correct per-gene zero rates, and samples from the learned quantile
    distribution for non-zero values.

    *log_lib*: optional float32 array of shape (n_cells,) with standardised
    log-library sizes, used when ``model.lib_size_conditioning`` is True.
    """
    # Detect model type by class, not by duck-typing: every backbone exposes a public
    # decode(), so "has decode but not decode_quantiles" does not separate them.
    from gpae.models.mse_ae import MSEAutoEncoder
    is_mse = isinstance(model, MSEAutoEncoder)

    orig_strategy = None
    if not is_mse:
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

            # Library-size conditioning: build augmented decoder input
            if log_lib is not None and not is_mse:
                lib_batch = torch.from_numpy(
                    log_lib[s:s + batch].astype(np.float32)
                ).to(device, non_blocking=True)
                dec_z = model._dec_input(z, lib_batch)
            else:
                dec_z = z

            if is_mse:
                recon = model.decode(z)
            else:
                q_hat = model.decode_quantiles(dec_z)
                logit0 = model.dec_zero(dec_z)
                pi0 = torch.sigmoid(logit0)
                recon = model._reconstruct_from_hurdle_quantiles(q_hat, pi0=pi0)
            recon_list.append(recon.cpu())

    if not is_mse:
        model.recon_strategy = orig_strategy
    return torch.cat(recon_list, dim=0).numpy()


def _reconstruct_checkpoint(model, ckpt_path, adata, device, recon_strategy,
                            batch_size, output_dir, task_name, stage_name,
                            log_lib=None, nb_counts=None, sample_latent=False):
    """Load a checkpoint, reconstruct, save, print QC stats."""
    print(f"\n{'='*60}")
    print(f"Stage: {stage_name}")
    print(f"Checkpoint: {ckpt_path}")

    if not os.path.exists(ckpt_path):
        # main() checks every checkpoint before loading the data; this catches one that vanished
        # since.
        raise SystemExit(f"[reconstruct] checkpoint not found: {ckpt_path}")

    # gpAE's own checkpoint (state dict + Python floats). weights_only=False, torch's default
    # before 2.6, loads it the same way on every torch version.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"  Model loaded ({sum(p.numel() for p in model.parameters()):,} params)")

    # Resolve log_lib from checkpoint stats if lib-size conditioning is on
    _recon_log_lib = log_lib
    if _recon_log_lib is None and getattr(model, "lib_size_conditioning", False):
        _lm = ckpt.get("lib_mean")
        _ls = ckpt.get("lib_std")
        if _lm is not None and _ls is not None:
            _lib_col = None  # caller should provide log_lib directly
            print(f"  Warning: lib_size_conditioning is on but no log_lib passed to _reconstruct_checkpoint")

    if nb_counts is not None:
        # NB-VAE: reconstruct from raw counts. sample=True (recon_strategy=sample) draws from
        # the NB so dispersion matches the data (comparable to scVI/CRPS); else px.mean.
        # The latent is the posterior mean unless sample_latent, which decodes from
        # z ~ q(z|x) -- with sample=True that is scVI's posterior_predictive_sample.
        _nb_sample = str(recon_strategy).lower() == "sample"
        print(f"  Reconstructing {adata.n_obs} cells (NB-VAE: counts -> log-norm, "
              f"{'sampled' if _nb_sample else 'expected'}"
              f"{', z ~ q(z|x)' if sample_latent else ''})...")
        recon_X = reconstruct_nb_lognorm(model, nb_counts, device, batch=batch_size,
                                         sample=_nb_sample, sample_latent=sample_latent)
    else:
        print(f"  Reconstructing {adata.n_obs} cells (strategy={recon_strategy})...")
        recon_X = _reconstruct_batched(
            model, adata.X, device,
            batch=batch_size,
            recon_strategy=recon_strategy,
            log_lib=_recon_log_lib,
        )
    print(f"  Reconstruction shape: {recon_X.shape}")

    # Save as h5ad
    recon_adata = ad.AnnData(
        X=recon_X,
        obs=adata.obs.copy(),
        var=adata.var.copy(),
    )
    # Record the readout only when it departs from the default, so a default run's file
    # carries no recon_readout entry.
    if sample_latent and nb_counts is not None:
        recon_adata.uns["recon_readout"] = {
            "latent": "sampled", "likelihood": "sampled" if _nb_sample else "mean"}
    # A sampled-latent run gets its own file ("_zsample") so it never overwrites the
    # default (posterior-mean) reconstruction of the same stage.
    _suffix = "_zsample" if (sample_latent and nb_counts is not None) else ""
    save_name = f"reconstructed_{task_name}_{stage_name}{_suffix}.h5ad"
    save_path = os.path.join(output_dir, save_name)
    recon_adata.write_h5ad(save_path)
    print(f"  Saved: {save_path}")

    # Basic QC stats (skip for large datasets to avoid OOM)
    if adata.n_obs > 100000:
        print(f"  Skipping QC stats ({adata.n_obs} cells > 100K threshold)")
    else:
        orig_X = adata.X
        if hasattr(orig_X, "toarray"):
            orig_dense = orig_X.toarray()
        else:
            orig_dense = np.asarray(orig_X)
        nz_mask = orig_dense > 0
        if nz_mask.any():
            nz_mse = float(np.mean(
                (orig_dense[nz_mask] - recon_X[nz_mask]) ** 2))
            nz_corr = float(np.corrcoef(
                orig_dense[nz_mask].ravel()[:100000],
                recon_X[nz_mask].ravel()[:100000],
            )[0, 1])
            print(f"  Non-zero MSE: {nz_mse:.4f}, corr: {nz_corr:.4f}")
        del orig_dense, nz_mask

    del recon_X, recon_adata
    gc.collect()


def _stats_dirs(cfg):
    """Where a pipeline run's iter_N checkpoints can be, most specific first.

    1. Where `gpAE train` with the same experiment and overrides writes them, as train_gpae.py
       computes it: <paths.output_dir>/probe_loop_<run>/stats, i.e. under
       results/<logger.wandb_config.name>, which need not be results/<task_name>. `gpAE encode-final`
       looks there too.
    2. <root>/results/<task_name>/<probe_loop>/stats and 3. <paths.output_dir>/run_<run>/<probe_loop>/stats,
       two fallback locations.
    reconstruct.probe_loop names the probe_loop_* directory; null (the default) means probe_loop_<run>.
    """
    probe_loop = getattr(cfg.reconstruct, "probe_loop", None) or f"probe_loop_{cfg.run}"
    out = str(cfg.paths.output_dir).replace("/modelling/", "/modelling_AE/")
    dirs = [os.path.join(out, probe_loop, "stats"),
            os.path.join(str(cfg.paths.root_dir), "results", str(cfg.task_name), probe_loop, "stats"),
            os.path.join(out, f"run_{cfg.run}", probe_loop, "stats")]
    return list(dict.fromkeys(dirs))


def _stage_checkpoints(cfg):
    """The (stage name, checkpoint path) pairs to reconstruct, every path checked to exist.

    Standalone mode (reconstruct.checkpoint_path): that file, labelled reconstruct.stage_name.
    Pipeline mode: the stages named in reconstruct.stages, or every iter_N the run produced, in the
    first existing directory of _stats_dirs(cfg).
    A checkpoint or a named stage that resolves to no file stops the run with a non-zero exit,
    before any data is loaded.
    """
    checkpoint_path = getattr(cfg.reconstruct, "checkpoint_path", None)
    if checkpoint_path is not None:
        # Standalone mode: single explicit checkpoint
        if not os.path.exists(checkpoint_path):
            raise SystemExit(f"[reconstruct] checkpoint not found: {checkpoint_path}")
        return [(getattr(cfg.reconstruct, "stage_name", "standalone"), checkpoint_path)]

    # Pipeline mode: the run's stats directory, then its stages
    candidates = _stats_dirs(cfg)
    stats_base = next((d for d in candidates if os.path.isdir(d)), None)
    if stats_base is None:
        raise SystemExit(
            f"[reconstruct] no stats directory of this run: looked in {candidates}. Train first "
            f"(with the same experiment and overrides), or pass --checkpoint <file.pt> "
            f"(reconstruct.checkpoint_path).")
    print(f"[reconstruct] stats dir: {stats_base}")

    stages = list(cfg.reconstruct.stages or [])
    # With no stage named, reconstruct every iter_N the run produced, i.e. every one that
    # holds a finetuned_model.pt.
    available = sorted(
        (d for d in os.listdir(stats_base) if d.startswith("iter_") and d.split("_")[1].isdigit()
         and os.path.exists(os.path.join(stats_base, d, "finetuned_model.pt"))),
        key=lambda d: int(d.split("_")[1]),
    )
    if not stages:
        stages = available
        print(f"[reconstruct] no stages given -> found {stages or 'none'} under {stats_base}")
    if not stages:
        raise SystemExit(
            f"[reconstruct] nothing to do: no iter_* checkpoints under {stats_base}. "
            f"Train first, or pass reconstruct.checkpoint_path=<file.pt>.")
    pairs = [(s, os.path.join(stats_base, s,
                              "ae_model_unweighted.pt" if s == "unweighted_init" else "finetuned_model.pt"))
             for s in stages]
    missing = [s for s, p in pairs if not os.path.exists(p)]
    if missing:
        raise SystemExit(
            f"[reconstruct] no checkpoint for stage(s) {missing} under {stats_base}. "
            f"Stages present in this run: {available or 'none'}. Name only those, or pass "
            f"--checkpoint <file.pt> (reconstruct.checkpoint_path).")
    return pairs


@hydra.main(version_base=None, config_path="../conf",
            config_name="reconstruct_gex")
def main(cfg: DictConfig):
    # ---- Seed ----
    seed = getattr(cfg, "seed", 42)
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- Which checkpoints: resolved first, so a missing one fails before the data loads ----
    stage_ckpts = _stage_checkpoints(cfg)

    # ---- Load and filter data (matching pipeline exactly) ----
    adata = _load_and_filter_data(cfg)

    # ---- Build model (backbone: nb_vae | hurdle-CRPS | mse) ----
    # NB-VAE must be checked FIRST: its config carries a dummy `quantile_depth`
    # (required by resolve_quantiles), so the _has_quantiles test would misroute it.
    _backbone = str(getattr(cfg.model, "backbone", "hurdle_crps"))
    _has_quantiles = (hasattr(cfg.train_params, "quantiles")
                      or hasattr(cfg.train_params, "quantile_depth"))
    _lib_cond = bool(getattr(cfg.model, "lib_size_conditioning", False))
    _lib_col  = getattr(cfg.model, "lib_size_column", None)
    _counts_layer = str(getattr(cfg.model, "counts_layer", "counts"))
    _nb_counts = None

    if _backbone == "nb_vae":
        from gpae.models.nb_vae import NBVAE
        if _counts_layer not in adata.layers:
            raise KeyError(f"NB-VAE recon needs raw counts in adata.layers['{_counts_layer}']")
        _nb_counts = adata.layers[_counts_layer]
        print(f"[reconstruct] NB-VAE backbone -> recon from counts layer '{_counts_layer}' "
              f"(px.mean -> normalize_total(1e4)+log1p)")
        model = NBVAE(
            input_dim=adata.n_vars,
            latent_dim=cfg.model.latent_dim,
            hidden_units=list(cfg.model.hidden_units),
            n_layers=int(getattr(cfg.model, "n_layers", 2)),
            beta_kl=float(getattr(cfg.model, "beta_kl", 1.0)),
            dropout=cfg.model.dropout,
            recon_weights=None,
            likelihood=str(getattr(cfg.model, "likelihood", "nb")),
            dispersion=str(getattr(cfg.model, "dispersion", "gene")),
            kl_warmup_iters=int(getattr(cfg.model, "kl_warmup_iters", 0)),
        ).to(device)
    elif _has_quantiles:
        resolved_quantiles = resolve_quantiles(cfg.train_params)
        model = AutoEncoder(
            input_dim=adata.n_vars,
            latent_dim=cfg.model.latent_dim,
            hidden_units=list(cfg.model.hidden_units),
            quantiles=resolved_quantiles,
            recon_strategy=getattr(cfg.train_params, "reconstruction", "sample"),
            beta=cfg.model.beta,
            dropout=cfg.model.dropout,
            lib_size_conditioning=_lib_cond,
        ).to(device)
    else:
        print("[reconstruct] Detected MSE AE config (no quantiles)")
        model = MSEAutoEncoder(
            input_dim=adata.n_vars,
            latent_dim=cfg.model.latent_dim,
            hidden_units=list(cfg.model.hidden_units),
            beta=cfg.model.beta,
            dropout=cfg.model.dropout,
        ).to(device)

    recon_strategy = getattr(cfg.reconstruct, "recon_strategy", "median")
    batch_size = int(getattr(cfg.reconstruct, "batch_size", 2048))
    output_dir = cfg.reconstruct.output_dir
    os.makedirs(output_dir, exist_ok=True)
    # NB-VAE only: decode from z ~ q(z|x), as scVI's posterior_predictive_sample does,
    # instead of the posterior mean. The hurdle-CRPS/MSE encoder is deterministic.
    sample_latent = bool(getattr(cfg.reconstruct, "sample_latent", False))
    if sample_latent and _nb_counts is None:
        print("[reconstruct] reconstruct.sample_latent=true ignored: this backbone's encoder "
              "is deterministic, so there is no posterior to sample (NB-VAE only).")
        sample_latent = False

    # ---- Prepare log_lib for reconstruction (if lib-size conditioning) ----
    if _lib_cond:
        _recon_log_lib_raw = extract_log_library_sizes(adata, column=_lib_col)
        # We'll standardise per-checkpoint below (stats may vary per stage)
        _recon_log_lib_raw_np = _recon_log_lib_raw  # keep raw for per-ckpt standardisation

    # ---- Reconstruct each checkpoint: the standalone one, or the pipeline's stages ----
    for stage_name, ckpt_path in stage_ckpts:
        _stage_log_lib = None
        if _lib_cond:
            _ckpt_tmp = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            _stage_log_lib, _, _ = standardize_log_lib(
                _recon_log_lib_raw_np,
                _ckpt_tmp.get("lib_mean"), _ckpt_tmp.get("lib_std"))
            del _ckpt_tmp

        _reconstruct_checkpoint(
            model, ckpt_path, adata, device, recon_strategy,
            batch_size, output_dir, cfg.task_name, stage_name,
            log_lib=_stage_log_lib, nb_counts=_nb_counts, sample_latent=sample_latent,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
