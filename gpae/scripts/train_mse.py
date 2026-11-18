"""
Train the MSE-AE baseline: one plain autoencoder with a single MSE reconstruction head -- no gene
weights, no refinement, no nnNU classifiers and NO library-size conditioning.

Usage (via the CLI -- the supported entry point):
    gpAE init --recipe default --backbone mse ... --name my_mse     # the step-matched config
    gpAE train --mse --experiment my_mse

What it does:

  * Library-size conditioning: none. MSEAutoEncoder.forward accepts log_lib and ignores it, and
    this trainer never computes one, so `model.lib_size_conditioning` / `model.lib_size_column`
    in the experiment config (`gpAE init` writes them for the MSE shape as for hurdle-CRPS) are
    inert here.
  * The scored model is the BEST eval-loss checkpoint, cache/model.pt, not the last step. The
    loss is evaluated on one batch every train_params.eval_freq steps; the latent is encoded
    from cache/model.pt, whose `step` / `best_eval_loss` record which step that was.
  * Validation cells are those with train_split == 'val'. With use_all_as_train (the default
    recipe's setting) every cell is 'train', so the evaluation batch is drawn from the training
    cells, through a second loader over the same cells.
  * The cohort is the per-(cell type, perturbation) PAIR filter of train_gpae.py: a cell
    survives only if its own pair has >= min_cells_per_ctpert training cells; controls always
    survive. The audit trail is written to ctpert_cell_filter.txt.
  * Adam(lr, betas) with no weight decay (optimizer.weight_decay is logged, not applied), and
    StepLR(step_size, gamma) from conf/optimizer/adam_AE.yaml -- step_size 100,000, so a run
    shorter than that never decays.
  * bfloat16 AMP on GPUs that support it (gpae.train.ae_es.train_amp), float32 on CPU.
  * An exception is printed ("An error occurred: ...") and logged, then re-raised, so a failed
    run exits non-zero.

Outputs (paths.output_dir/run_<run>/; <run> is incremented while the directory exists):
    cache/model.pt              best eval-loss checkpoint -- the scored model
    cache/last.pt               the last step
    ctpert_cell_filter.txt      the per-pair cell filter, KEEP/EXCL per (cell type, perturbation)
    latent_embeddings.h5ad      latent of every kept cell (train, val and held-out), from cache/model.pt
"""

import hydra
from omegaconf import DictConfig
import scanpy as sc
import traceback
import os
import torch
from pathlib import Path

from gpae.train.ae_es import train_amp as AE_train
from gpae.models.mse_ae import MSEAutoEncoder
from gpae.utils.loaders import AELoader
from gpae.utils.utils import _encode_batched, seed_everything


@hydra.main(version_base=None, config_path="../conf", config_name="train_AE")
def main(cfg: DictConfig):
    logger = None
    failed = False
    try:
        # -------------------- Set Random Seed --------------------
        # random / numpy / torch (CPU and every GPU); nothing is seeded when seed is null.
        if cfg.seed is not None:
            seed_everything(cfg.seed)

        # -------------------- Set output directories -------------------
        output_dir = cfg.paths.output_dir
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[mse_ae] Using device: {device}")

        if cfg.Modelling.method == 'AE':
            output_dir = output_dir.replace("/modelling/", "/modelling_AE/")
        else:
            raise ValueError(f"Invalid method: {cfg.Modelling.method}")

        output_dir = os.path.join(output_dir, f"run_{cfg.run}")
        i = cfg.run
        while os.path.exists(output_dir):
            i += 1
            output_dir = output_dir.replace(f"run_{i-1}", f"run_{i}")

        os.makedirs(output_dir, exist_ok=True)
        plots_dir = os.path.join(output_dir, "plots")
        stats_dir = os.path.join(output_dir, "stats")
        cache_dir = os.path.join(output_dir, "cache")
        os.makedirs(plots_dir, exist_ok=True)
        os.makedirs(stats_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)

        # -------------------- Initialize Logger --------------------
        logger = hydra.utils.instantiate(cfg.logger)
        logger.log({"batch size": cfg.batch_size,
                    "learning rate": cfg.optimizer.lr,
                    "weight_decay": cfg.optimizer.weight_decay,
                    "scheduler_step_size": cfg.optimizer.scheduler.step_size,
                    "scheduler_gamma": cfg.optimizer.scheduler.gamma,
                    "regularization_beta": cfg.model.beta})
        print(f"[mse_ae] Logging to W&B Project: {cfg.logger.wandb_config.project}")

        # -------------------- Load data --------------------
        data_path = os.path.abspath(
            os.path.join(cfg.data.processed_dir, cfg.data.processed_file_name))
        print(f"[mse_ae] Loading dataset from: {data_path}")
        adata = sc.read_h5ad(data_path)

        # Handle use_all_as_train and train_split
        _use_all_as_train = bool(cfg.get("use_all_as_train", False))
        if "train_split" not in adata.obs.columns:
            print("[mse_ae] 'train_split' column not found — adding all cells as 'train'")
            adata.obs["train_split"] = "train"
        elif _use_all_as_train:
            n_overridden = int((adata.obs["train_split"] != "train").sum())
            if n_overridden > 0:
                print(f"[mse_ae] use_all_as_train=True — overriding "
                      f"{n_overridden} non-train cells → 'train'")
                adata.obs["train_split"] = "train"

        adata_ct = adata[adata.obs[cfg.cell_type_column].isin(
            cfg.cell_types_of_interest)].copy()
        pert_col = getattr(cfg.data, "perturbation_column", "perturbation")
        ctrl_cond = getattr(cfg, "control_condition", "control")
        ct_col = cfg.cell_type_column

        if cfg.perturbations_of_interest is not None:
            poi = list(cfg.perturbations_of_interest)
        else:
            poi = [p for p in adata_ct.obs[pert_col].unique() if p != ctrl_cond]
            print(f"[mse_ae] auto-discovered {len(poi)} perturbations from data")

        # ---- Filter: keep only (cell_type, perturbation) PAIRS with enough train cells ----
        # The rule of train_gpae.py: a cell survives only if ITS OWN (ct, pert) pair clears the
        # threshold; controls always survive.
        _probe = cfg.get("probe", {})
        min_cells_ctpert = int(cfg.get("min_cells_per_ctpert",
                                       getattr(_probe, "min_cells_per_ctpert", 75)))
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
        print(f"[mse_ae] min_cells_per_ctpert={min_cells_ctpert} (per-PAIR filter): "
              f"{len(_poi_any)} perts with >=1 valid CT, {_n_excl} fully excluded, "
              f"{len(_valid_ctpert)} valid (ct,pert) pairs")
        try:
            os.makedirs(output_dir, exist_ok=True)
            with open(os.path.join(output_dir, "ctpert_cell_filter.txt"), "w") as _fh:
                _fh.write(f"min_cells_per_ctpert = {min_cells_ctpert} (per-PAIR filter)\n\n")
                _fh.write("status\tct\tpert\tn_train_cells\n")
                _fh.write("\n".join(_filter_lines) + "\n")
        except Exception as _e:
            print(f"[mse_ae] could not write the filter audit trail: {_e}")
        poi = sorted(_poi_any)
        # ---- end filter ----

        # Subset: control cells + cells whose own (ct, pert) pair passed
        _obs = adata_ct.obs
        _valid_keys = set(f"{_c}|||{_p}" for _c, _p in _valid_ctpert)
        _keys = _obs[ct_col].astype(str) + "|||" + _obs[pert_col].astype(str)
        subset_mask = (_obs[pert_col] == ctrl_cond) | _keys.isin(_valid_keys)
        pert_adata = adata_ct[subset_mask]

        features = cfg.features
        if features != 'all':
            pert_adata = pert_adata[:, features]
        train_adata = pert_adata[pert_adata.obs['train_split'] == 'train']
        test_adata = pert_adata[pert_adata.obs['train_split'] == 'val']
        if test_adata.n_obs == 0:
            print("[mse_ae] No validation cells found — using train data for validation")
            test_adata = train_adata

        # -------------------- Initialize Loaders --------------------
        # No log_lib (no library-size conditioning), no boosts, no category codes: each step
        # yields (X, None). The validation loader is a second AELoader even when it covers the
        # training cells. Both draw from numpy's global RNG, so validation and training batches
        # come from one random stream.
        train_loader = AELoader(
            train_adata,
            batch_size=cfg.batch_size,
            ct_key=cfg.cell_type_column,
            pert_key=pert_col,
            base_sampling="proportion",
            boosts=None,
        )
        valid_loader = AELoader(
            test_adata,
            batch_size=cfg.batch_size,
            ct_key=cfg.cell_type_column,
            pert_key=pert_col,
            base_sampling="proportion",
            boosts=None,
        )

        # -------------------- MSE AE Model --------------------
        model = MSEAutoEncoder(
            input_dim=train_adata.n_vars,
            latent_dim=cfg.model.latent_dim,
            hidden_units=cfg.model.hidden_units,
            beta=cfg.model.beta,
            dropout=cfg.model.dropout,
        ).to(device)
        print(f"[mse_ae] model: {sum(p.numel() for p in model.parameters()):,} params")

        # -------------------- Optimizer --------------------
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg.optimizer.lr,
            betas=cfg.optimizer.betas,
        )

        scheduler = None
        if cfg.optimizer.scheduler:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=cfg.optimizer.scheduler.step_size,
                gamma=cfg.optimizer.scheduler.gamma,
            )

        # -------------------- Training --------------------
        AE_train(
            outdir=Path(output_dir),
            model=model,
            optimizer=optimizer,
            trainloader=train_loader,
            logger=logger,
            n_iters=cfg.train_params.n_iters,
            eval_freq=cfg.train_params.eval_freq,
            logs_freq=cfg.train_params.logs_freq,
            cache_freq=cfg.train_params.cache_freq,
            logs_freq_heavy=getattr(cfg.train_params, "logs_freq_heavy", 100),
            restore_path=Path(os.path.join(cache_dir, "last.pt")),
            validloader=valid_loader,
            scheduler=scheduler,
            device=device,
            tag="AE_MSE",
        )
        checkpoint_path = os.path.join(cache_dir, "model.pt")
        print(f"[mse_ae] Training complete. Checkpoint: {checkpoint_path}")

        # -------------------- Encode all cells → save latent embeddings ----------
        # The BEST eval-loss checkpoint, not the last step (see the module docstring).
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state["model_state"])
        model.eval()

        print(f"[mse_ae] Encoding {pert_adata.n_obs} cells...")
        latent_codes = _encode_batched(model, pert_adata.X, device)
        print(f"[mse_ae] Latent shape: {latent_codes.shape}")

        encoded_adata = sc.AnnData(
            X=latent_codes,
            obs=pert_adata.obs.copy(),
        )
        encoded_adata.var_names = [
            f"latent_{i}" for i in range(cfg.model.latent_dim)]

        latent_path = os.path.join(output_dir, "latent_embeddings.h5ad")
        encoded_adata.write(latent_path)
        print(f"[mse_ae] Saved latent embeddings: {latent_path}")

    except Exception:
        failed = True
        tb = traceback.format_exc()
        if logger is not None:
            logger.log({"error": tb})
        print(f"An error occurred: {tb}")
        raise

    finally:
        if logger is not None:
            import threading
            t = threading.Thread(target=logger.finish, daemon=True)
            t.start()
            t.join(timeout=30)
            if t.is_alive():
                print("W&B finish timed out after 30s — force exiting.")
                os._exit(1 if failed else 0)
            else:
                print("W&B run finished.")


if __name__ == "__main__":
    main()
