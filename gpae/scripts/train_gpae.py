# =============================================================================
# Iterative perturbation-aware representation learning pipeline
# =============================================================================
# Outer loop:
#   1. Weighted Welch's t-test → per-gene p-values
#   2. Hill equation gene weighting → smooth reconstruction weights
#   3. Train/finetune hurdle-CRPS autoencoder with gene weights
#   4. GPU-batched PU classifiers → per-cell posteriors (r_oof)
#   5. r-weighted Welch tests → refined gene weights → repeat
#
# Sampling boosts via Gini-based concentration scoring:
#   pairs with few very high-weight genes (specific effects) get oversampled.
# r-weighted control arm in Welch tests (iter 2+) via ctrl_weight_mode.
# tau decayed each outer iter.
# =============================================================================
# Set BLAS thread limits before any numpy/torch import so they actually take effect.
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hydra
from omegaconf import DictConfig
import scanpy as sc
import traceback, hashlib, time, gc
import numpy as np
import torch

print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'NOT SET')}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM free: {torch.cuda.mem_get_info(0)[0] / 1e9:.1f} GB")
else:
    print("!!! NO GPU DETECTED — WILL RUN ON CPU !!!")

import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed

from gpae.models.ae import (
    AutoEncoder,
)
from gpae.utils.loaders import AELoader
from gpae.train.ae_es import train_amp as AE_train
from gpae.train.batched_clf import run_batched_clf_pipeline
from gpae.utils.utils import (
    _encode_batched, sigmoid_u, _stable_seed,
    WelchTEngine, _write_group_table,
    compute_gene_weights, resolve_quantiles,
    extract_log_library_sizes, standardize_log_lib,
    latent_global_scale, seed_everything,
)


class Timer:
    def __init__(self, label=""):
        self.label = label
        self.records = []
        self._t0 = None
        self._current = None

    def start(self, name):
        now = time.time()
        if self._current is not None:
            self.records.append((self._current, now - self._t0))
        self._current = name
        self._t0 = now
        return self

    def stop(self):
        if self._current is not None:
            self.records.append((self._current, time.time() - self._t0))
        self._current = None
        self._t0 = None

    def summary(self):
        total = sum(d for _, d in self.records)
        print(f"\n{'='*60}")
        print(f" TIMING SUMMARY — {self.label}")
        print(f"{'='*60}")
        for name, dur in self.records:
            pct = 100.0 * dur / total if total > 0 else 0
            print(f"  {name:40s} {dur:8.1f}s  ({pct:5.1f}%)")
        print(f"  {'TOTAL':40s} {total:8.1f}s")
        print(f"{'='*60}\n")
        return self.records

@hydra.main(version_base=None, config_path="../conf", config_name="train_pipeline")
def main(cfg: DictConfig):
    logger = None
    try:
        # -------------------- Setup --------------------
        # seeds random/numpy/torch-CPU/torch-CUDA; see the docstring for what a fixed
        # seed does and does not guarantee under bfloat16 AMP.
        _seed = seed_everything(cfg.get('seed', None))
        print(f"[loop] seed: {_seed}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[loop] device: {device}")

        output_dir = cfg.paths.output_dir.replace("/modelling/", "/modelling_AE/")
        output_dir = os.path.join(output_dir, f"probe_loop_{cfg.run}")
        stats_dir = os.path.join(output_dir, "stats")
        os.makedirs(stats_dir, exist_ok=True)

        logger = hydra.utils.instantiate(cfg.logger)
        logger.log({"loop/output_dir": output_dir})

        # -------------------- Load data --------------------
        data_path = os.path.abspath(os.path.join(cfg.data.processed_dir, cfg.data.processed_file_name))
        print(f"[loop] loading: {data_path}")
        adata = sc.read_h5ad(data_path)

        u_col     = getattr(cfg.data, "u_column", "u")
        g_col     = getattr(cfg.data, "guide_column", "guide")
        pert_col  = getattr(cfg.data, "perturbation_column", "perturbation")
        ctrl_cond = getattr(cfg, "control_condition", "control")
        ct_col    = cfg.cell_type_column

        _use_all_as_train = bool(cfg.get("use_all_as_train", False))
        if "train_split" not in adata.obs.columns:
            print("[loop] 'train_split' column not found — adding all cells as 'train'")
            adata.obs["train_split"] = "train"
        elif _use_all_as_train:
            n_overridden = int((adata.obs["train_split"] != "train").sum())
            if n_overridden > 0:
                print(f"[loop] use_all_as_train=True — overriding train_split for {n_overridden} non-train cells → 'train'")
                adata.obs["train_split"] = "train"

        adata_ct = adata[adata.obs[cfg.cell_type_column].isin(cfg.cell_types_of_interest)]
        if cfg.perturbations_of_interest is None:
            poi = [p for p in adata_ct.obs[pert_col].unique() if p != ctrl_cond]
            print(f"[loop] auto-discovered {len(poi)} perturbations from data")
        else:
            poi = list(cfg.perturbations_of_interest)
        # ---- Filter: drop ct×pert pairs with too few train cells ----
        min_cells_ctpert = int(getattr(cfg.probe, "min_cells_per_ctpert", 75))
        _train_obs = adata_ct.obs[adata_ct.obs["train_split"] == "train"]
        _valid_ctpert = set()
        _poi_any = set()
        _filter_lines = []
        for _p in poi:
            for _ct in list(cfg.cell_types_of_interest):
                _n = int(((_train_obs[ct_col] == _ct) & (_train_obs[pert_col] == _p)).sum())
                _tag = "KEEP" if _n >= min_cells_ctpert else "EXCL"
                _filter_lines.append(f"{_tag}\t{_ct}\t{_p}\t{_n}")
                if _n >= min_cells_ctpert:
                    _valid_ctpert.add((_ct, _p))
                    _poi_any.add(_p)
        _n_excl = len(poi) - len(_poi_any)
        print(f"[loop] min_cells_per_ctpert={min_cells_ctpert} (per-CT filter): "
              f"{len(_poi_any)} perts with >=1 valid CT, {_n_excl} fully excluded, "
              f"{len(_valid_ctpert)} valid (ct,pert) pairs")
        with open(os.path.join(stats_dir, "ctpert_cell_filter.txt"), "w") as _fh:
            _fh.write(f"min_cells_per_ctpert = {min_cells_ctpert} (per-CT filter)\n\n")
            _fh.write("status\tct\tpert\tn_train_cells\n")
            for _l in _filter_lines:
                _fh.write(_l + "\n")
        poi = sorted(_poi_any)
        # ---- end filter ----

        # Subset: keep ctrl cells + cells whose (ct, pert) pair passed the filter
        _obs = adata_ct.obs
        _valid_keys = set(f"{ct}|||{p}" for ct, p in _valid_ctpert)
        _keys = _obs[ct_col].astype(str) + "|||" + _obs[pert_col].astype(str)
        subset_mask = (_obs[pert_col] == ctrl_cond) | _keys.isin(_valid_keys)
        pert_adata = adata_ct[subset_mask]
        features = cfg.features
        if features != "all":
            pert_adata = pert_adata[:, features]

        if g_col not in pert_adata.obs:
            raise KeyError(f"Missing guide_column '{g_col}' in adata.obs.")
        if u_col not in pert_adata.obs:
            # u enters only as `logits + tau * u` in batched_predict, so at tau == 0 it is
            # genuinely unread and demanding it would block a valid run. At tau != 0,
            # filling it silently would be numerically identical to forcing tau = 0 while
            # the config still says 0.25 -- that must never happen quietly.
            _tau = float(getattr(cfg.probe, "clf_tau", 0.5))   # same default as line ~204
            if _tau != 0.0:
                raise KeyError(
                    f"Missing u_column '{u_col}' in adata.obs, and probe.clf_tau="
                    f"{_tau} (non-zero) reads it. Generate it with "
                    f"gpae.utils.preprocessing.add_umi_rank_z(adata, pert_col=..., "
                    f"umi_col=...) and assign to adata.obs['{u_col}'], or set "
                    f"probe.clf_tau=0.0 to run without it."
                )
            print(f"[pipeline] u_column '{u_col}' absent and clf_tau=0.0 -> filling zeros "
                  f"(u is only read as tau*u, so this is exact).", flush=True)
            pert_adata.obs[u_col] = np.zeros(pert_adata.n_obs, dtype=np.float32)

        # The train_split contract:
        #   'train'  -> fits everything (gene weights, AE, PU probe)
        #   'val'    -> validation during AE training only
        #   anything else ('test', ...) -> HELD OUT of every fitting step and of
        #        validation, but still encoded at the end, so a user who supplies a
        #        train/test split gets latents for their test cells without those cells
        #        ever influencing what was fit.
        _split = pert_adata.obs['train_split'].astype(str).values
        train_adata = pert_adata[_split == 'train']
        if _use_all_as_train:
            val_adata = train_adata
        else:
            val_adata = pert_adata[_split == 'val']
            if val_adata.n_obs == 0:
                print("[loop] no cells labelled 'val' — validating on the training set. "
                      "Held-out cells are NOT used for validation; label them 'val' if you "
                      "want them to be.")
                val_adata = train_adata
        _held_mask = ~np.isin(_split, ['train', 'val'])
        held_adata = pert_adata[_held_mask]
        if held_adata.n_obs:
            print(f"[loop] held out {held_adata.n_obs} cells "
                  f"({', '.join(sorted(set(_split[_held_mask])))}) — excluded from gene "
                  f"weights, AE training and the probe; encoded at the end.")

        ct_cats  = pert_adata.obs[ct_col].astype("category").cat.categories.tolist()
        guide_cats_all = pert_adata.obs[g_col].astype("category").cat.categories.tolist()
        pert_guide_cats = [g for g in guide_cats_all if g != ctrl_cond]

        n_ct = len(ct_cats)
        n_guides_pert = len(pert_guide_cats)
        n_channels = n_ct * n_guides_pert
        print(f"[loop] channels = cell_types({n_ct}) × guides({n_guides_pert}) = {n_channels}")

        u_train = train_adata.obs[u_col].values.astype(np.float32)
        u_val   = val_adata.obs[u_col].values.astype(np.float32)

        input_dim  = train_adata.n_vars
        latent_dim = cfg.model.latent_dim
        hidden     = cfg.model.hidden_units

        # Backbone: "hurdle_crps" (default) or "nb_vae" (scVI-style, wraps scvi.module.VAE).
        _backbone = str(getattr(cfg.model, "backbone", "hurdle_crps"))
        _counts_layer = "counts" if _backbone == "nb_vae" else None
        if _backbone == "nb_vae":
            print(f"[loop] backbone=nb_vae → model on raw counts layer '{_counts_layer}'")

        # Optional probe input rescaling (off by default).  When enabled, the classifier's
        # latent input is rescaled by a single GLOBAL scalar to a sweet-spot mean-per-dim std.
        _clf_scale_cfg = getattr(cfg.probe, "clf_input_scale", None)
        _clf_scale_on  = bool(getattr(_clf_scale_cfg, "enabled", False)) if _clf_scale_cfg is not None else False
        _clf_scale_tgt = float(getattr(_clf_scale_cfg, "target_std", 0.03)) if _clf_scale_cfg is not None else 0.03

        max_outer = int(getattr(cfg.probe, "max_outer_iters", 3))
        welch_gamma = float(getattr(cfg.probe, "welch_gamma", 1.0))
        clf_tau  = float(getattr(cfg.probe, "clf_tau", 0.5))
        init_pi = float(getattr(cfg.probe, "init_pi", 0.5))
        ctrl_threshold = float(getattr(cfg.probe, "ctrl_mean_r_threshold", 0.15))

        oof_k = int(getattr(cfg.probe, "oof_k_folds", 4))

        # Gene weighting params — shared between modes
        mask_alpha_target = float(getattr(cfg.probe, "mask_weight", 500.0))
        bonferroni_alpha_u = float(getattr(cfg.probe, "bonferroni_alpha_u", 0.05))
        bonferroni_alpha_r = float(getattr(cfg.probe, "bonferroni_alpha_r", 0.05))
        cap_per_category   = int(getattr(cfg.probe, "cap_per_category", 100))

        hill_n       = float(getattr(cfg.probe, "hill_n", 2.0))
        hill_B_max_cfg = getattr(cfg.probe, "hill_B_max", None)
        if hill_B_max_cfg is not None:
            hill_B_max_cfg = float(hill_B_max_cfg)
        breadth_norm = str(getattr(cfg.probe, "breadth_norm", "none"))
        # --- L2 / L3 levers.  Defaults reproduce the historical behaviour exactly:
        #     pair_mass_knee=None -> B_max, pair_mass_gamma=0.0 -> hard clip;
        #     boost_profile="monotone", boost_range=(1.0, 5.0).
        _pmk = getattr(cfg.probe, "pair_mass_knee", None)
        pair_mass_knee = None if _pmk is None else float(_pmk)
        pair_mass_gamma = float(getattr(cfg.probe, "pair_mass_gamma", 0.0))
        boost_profile = str(getattr(cfg.probe, "boost_profile", "monotone"))
        _br = getattr(cfg.probe, "boost_range", None)
        boost_range = None if _br is None else (float(_br[0]), float(_br[1]))
        hump_center = float(getattr(cfg.probe, "hump_center", 0.80))
        hump_width = float(getattr(cfg.probe, "hump_width", 0.15))
        breadth_w_threshold = float(getattr(cfg.probe, "breadth_w_threshold", 10.0))

        ctrl_weight_mode = str(getattr(cfg.probe, "ctrl_weight_mode", "r_matched"))
        assert ctrl_weight_mode in ("r_matched", "unweighted")
        print(f"[loop] ctrl_weight_mode for r-Welch: {ctrl_weight_mode}")

        u_center = float(getattr(cfg.probe, "u_sigmoid_center", float(np.median(u_train))))
        u_scale  = float(getattr(cfg.probe, "u_sigmoid_scale", float(np.std(u_train) + 1e-6)))

        init_iters = int(getattr(cfg.train_params, "init_ae_iters", 100))
        cont_iters = int(getattr(cfg.train_params, "cont_ae_iters", 100))

        # Configurable values (previously hardcoded)
        gradient_clip = float(getattr(cfg.probe, "gradient_clip", 5.0))
        tau_decay_factor = float(getattr(cfg.probe, "tau_decay_factor", 0.5))
        max_welch_workers = int(getattr(cfg.probe, "max_welch_workers", 8))

        # Resolve quantiles (explicit list or quantile_depth)
        resolved_quantiles = resolve_quantiles(cfg.train_params)

        # Library-size conditioning (optional)
        _lib_cond = bool(getattr(cfg.model, "lib_size_conditioning", False))
        _lib_col  = getattr(cfg.model, "lib_size_column", None)
        _lib_mean = _lib_std = None
        _train_log_lib = _val_log_lib = None

        if _lib_cond:
            _log_lib_all = extract_log_library_sizes(pert_adata, column=_lib_col)
            _train_mask = pert_adata.obs["train_split"].values == "train"
            _, _lib_mean, _lib_std = standardize_log_lib(_log_lib_all[_train_mask])
            _train_log_lib, _, _ = standardize_log_lib(_log_lib_all[_train_mask], _lib_mean, _lib_std)
            _val_mask = pert_adata.obs["train_split"].values == "val"
            if _val_mask.any():
                _val_log_lib, _, _ = standardize_log_lib(_log_lib_all[_val_mask], _lib_mean, _lib_std)
            else:
                _val_log_lib = _train_log_lib
            print(f"[loop] lib-size conditioning: mean={_lib_mean:.3f}, std={_lib_std:.3f}")

        if _backbone == "nb_vae":
            from gpae.models.nb_vae import NBVAE
            model = NBVAE(
                input_dim=input_dim,
                latent_dim=latent_dim,
                hidden_units=hidden,
                n_layers=int(getattr(cfg.model, "n_layers", 2)),
                beta_kl=float(getattr(cfg.model, "beta_kl", 1.0)),
                dropout=cfg.model.dropout,
                recon_weights=None,
                likelihood=str(getattr(cfg.model, "likelihood", "nb")),
                dispersion=str(getattr(cfg.model, "dispersion", "gene")),
                kl_warmup_iters=int(getattr(cfg.model, "kl_warmup_iters", 0)),
            ).to(device)
        else:
            model = AutoEncoder(
                input_dim=input_dim,
                latent_dim=latent_dim,

                hidden_units=hidden,
                quantiles=resolved_quantiles,
                recon_strategy=getattr(cfg.train_params, "reconstruction", "sample"),
                beta=cfg.model.beta,
                recon_weights=None,
                dropout=cfg.model.dropout,
                lib_size_conditioning=_lib_cond,
            ).to(device)

        ae_lr   = getattr(cfg.optimizer, "lr", 1e-3)
        ae_betas = getattr(cfg.optimizer, "betas", (0.9, 0.999))

        genes_all     = np.array(train_adata.var_names)
        n_genes_total = len(genes_all)

        # -------------------- Random-weight ablation (off by default) --------------------
        # Holds architecture, hyperparameters, iteration count, and the weight *distribution*
        # fixed; only scrambles WHICH gene receives which reconstruction weight, via a single
        # fixed gene->gene bijection computed ONCE here (before the outer loop) and reused
        # identically every outer iteration.  Because `perm` is fixed outside the loop, the same
        # remap is applied at every iteration and persists identically to the saved recon_weights
        # .npy — i.e. "consistent across iterations".  Backbone-agnostic (both hurdle-CRPS and
        # NB-VAE read model.recon_weights).
        _ablation_cfg    = getattr(cfg, "ablation", None)
        _permute_weights = bool(getattr(_ablation_cfg, "permute_weights", False)) \
            if _ablation_cfg is not None else False
        _perm_seed = int(getattr(_ablation_cfg, "perm_seed", cfg.seed or 0)) \
            if _ablation_cfg is not None else (cfg.seed or 0)
        if _permute_weights:
            _weight_perm = np.random.default_rng(_perm_seed).permutation(n_genes_total)
            print(f"[loop][ablation] permute_weights=True — scrambling gene->gene weight "
                  f"assignment (perm_seed={_perm_seed}, n_genes={n_genes_total}). The weight "
                  f"DISTRIBUTION is unchanged; only which gene receives which weight is shuffled.")
        else:
            _weight_perm = None

        # ---- uniform-weights control (ablation.uniform_weights, default False) ----
        # THE control for "does the weighting do the work?": the identical iterative loop -- same
        # number of training segments, same 4 cold Adam restarts, same classifier and Welch stages --
        # with every gene weight forced to 1. The single-segment unweighted script cannot serve as
        # this control because it also differs in step budget (its n_iters vs init + 2*cont) and in
        # optimizer restarts, so a gap there mixes three causes.
        # All-ones is numerically EXACT: models/ae.py returns torch.ones(1, G) for recon_weights=None
        # and the same tensor for a vector of ones, and the loss divides by w_mean = 1.0.
        _uniform_weights = bool(getattr(_ablation_cfg, "uniform_weights", False)) \
            if _ablation_cfg is not None else False
        if _uniform_weights:
            print("[loop][ablation] uniform_weights=True — every gene weight forced to 1.0. The "
                  "loop, the segment count, the optimizer restarts and the classifier all still "
                  "run; only the weight VALUES are neutralised.")
            if _permute_weights:
                raise ValueError("ablation.uniform_weights and ablation.permute_weights are "
                                 "mutually exclusive: permuting a vector of ones is a no-op, so "
                                 "setting both silently means 'uniform'.")

        def _apply_weight_ablation(w):
            """Weight-ablation hook applied to every (G,) weight vector before it reaches the model.

            `uniform_weights` -> all ones (the no-weighting control).
            `permute_weights` -> a fixed gene->gene bijection (same distribution, wrong genes).
            Neither set -> identity. Applied before the recon_weights*.npy dump, so the saved
            diagnostic always matches what the model actually trained on.
            """
            if _uniform_weights:
                return np.ones_like(w)
            return w if _weight_perm is None else w[_weight_perm]

        # ---- per-category weights (probe.per_category_weights, default False) ----
        # Default off, so with the key unset this file behaves exactly as before.
        _per_cat_w = bool(getattr(cfg.probe, "per_category_weights", False))
        if _per_cat_w:
            print("[loop] per_category_weights=True -> recon_weights is (C, G); each cell is "
                  "weighted by ITS OWN pair's genes instead of the max over all pairs")

        def _build_per_category_weights(per_pair, loader, tag):
            """(C, G) weight matrix whose row order matches `loader`'s category codes.

            The default path reduces every pair's weight vector to one (G,) row with an elementwise
            max, so a cell is weighted by whichever pair won each gene -- a weak pair's genes have
            to out-compete thousands of others to be seen at all.  Here row c holds the weights of
            category `loader.cat_names[c]`, and `AELoader(emit_categories=True)` hands the trainer
            the category code of every sampled cell, so each cell gets its own pair's emphasis.

            Categories with no Welch result -- controls, and pairs dropped by the min-cell or
            min-ctrl gates -- stay at the 1.0 background, i.e. exactly the emphasis the unweighted
            objective gives them.  That also keeps controls from being down-weighted relative to
            any pair, which would manufacture separation rather than measure it.
            """
            # The per-category path builds its matrix from `per_pair` directly, bypassing
            # `_apply_weight_ablation`. Without this guard, permute/uniform would be applied to the
            # saved (G,) diagnostic but NOT to the (C,G) matrix the model actually trains on --
            # model and diagnostic would silently disagree.
            if _uniform_weights:
                raise ValueError("probe.per_category_weights with ablation.uniform_weights is not "
                                 "supported: the (C,G) matrix is built from the per-pair weights "
                                 "and would bypass the ablation. Use uniform_weights alone.")
            if _weight_perm is not None:
                raise ValueError("probe.per_category_weights with ablation.permute_weights is not "
                                 "supported: the (C,G) matrix is built from the per-pair weights "
                                 "and would bypass the permutation, so the saved recon_weights.npy "
                                 "would not match what the model trained on.")
            names = loader.cat_names
            W = np.ones((len(names), n_genes_total), dtype=np.float32)
            n_hit = 0
            for c, name in enumerate(names):
                gw = per_pair.get(name)
                if gw is None:
                    continue
                gidx, wv = gw
                if gidx.size:
                    W[c, gidx] = np.maximum(W[c, gidx], wv)
                    n_hit += 1
            print(f"[loop] per-category weights ({tag}): {n_hit}/{len(names)} categories carry "
                  f"weights, matrix {W.shape} = {W.nbytes / 1e6:.0f} MB, "
                  f"max={W.max():.2f}, mean={W.mean():.4f}")
            if n_hit == 0:
                raise RuntimeError(
                    "per_category_weights=True but no category matched a Welch pair key. The "
                    "loader's category names are f'{ct}|{pert}' and so are the weight keys, so a "
                    "total mismatch means the loader and the Welch stage saw different columns.")
            return torch.from_numpy(W)

        ct_cats_   = train_adata.obs[ct_col].astype("category").cat.categories.tolist()
        pert_all   = train_adata.obs[pert_col].astype("category").cat.categories.tolist()
        pert_nc    = [p for p in pert_all if p != ctrl_cond]
        n_ct_, n_pert_nc = len(ct_cats_), len(pert_nc)

        ct_to_i   = {c: i for i, c in enumerate(ct_cats_)}
        pert_to_i = {p: i for i, p in enumerate(pert_nc)}

        ct_idx_train   = train_adata.obs[ct_col].map(ct_to_i).astype(int).values
        pert_idx_train = np.array([pert_to_i.get(p, -1) for p in train_adata.obs[pert_col].astype(str).values], dtype=int)
        group_ctpert_train = np.where(
            pert_idx_train >= 0,
            ct_idx_train * n_pert_nc + pert_idx_train,
            -1
        ).astype(int)
        is_control_train = (train_adata.obs[pert_col].values == ctrl_cond)

        # -------------------- OUTER LOOP --------------------
        for outer_idx in range(1, max_outer + 1):
            print(f"\n================== OUTER ITER {outer_idx} ==================\n")
            T = Timer(label=f"OUTER ITER {outer_idx}")  
            iter_dir = os.path.join(stats_dir, f"iter_{outer_idx}")
            os.makedirs(iter_dir, exist_ok=True)

            welch_ctrl_mode = ctrl_weight_mode

            welch = WelchTEngine(
                min_pos_eff=getattr(cfg.probe, "welch_min_pos_eff", 10.0),
                min_ctrl_cells=getattr(cfg.probe, "welch_min_ctrl", 20),
                min_var=1e-6,
                weight_gamma=welch_gamma,
                ctrl_weight_mode=welch_ctrl_mode,
                variance_moderation=str(getattr(cfg.probe, "variance_moderation", "s0")),
                se_moderation_quantile=float(getattr(cfg.probe, "se_moderation_quantile", 0.5)),
            )
            genes_arr = genes_all

            # ============ (A0) ITER 1: u-based Welch → gene weights → initial AE ============
            if outer_idx == 1:
                T.start("A0_u_welch_tests")
                print("[loop] ITER1: running u-based Welch (weights = sigmoid(u))…")
                u_w_train = sigmoid_u(u_train, center=u_center, scale=u_scale)
                _X_sp = train_adata.X   # sparse view; densified per-pair inside _group_stats_sparse

                def _welch_u_pair(ct_i, ct_name, p_i, p_name):
                    ctrl_mask_ct = is_control_train & (ct_idx_train == ct_i)
                    if ctrl_mask_ct.sum() < welch.min_ctrl:
                        return None
                    g_id = ct_i * n_pert_nc + p_i
                    mask = (group_ctpert_train == g_id)
                    res  = welch._group_stats_sparse(u_w_train, _X_sp, mask, ctrl_mask_ct)
                    if res is None:
                        return None
                    delta_, t, df, p, q, n_pos_eff, n_ctrl = res
                    _write_group_table("u", ct_name, p_name, delta_, t, df, p, q,
                                       n_pos_eff, n_ctrl, iter_dir=iter_dir, genes_arr=genes_arr)
                    _safe_ct   = ct_name.replace("/", "-")
                    _safe_pert = p_name.replace("/", "-")
                    return (ct_name, p_name,
                            os.path.join(iter_dir, f"meanstd_u_{_safe_ct}__{_safe_pert}.csv"),
                            genes_arr, p)

                _welch_pairs = [(ct_i, ct_name, p_i, p_name)
                                for ct_i, ct_name in enumerate(ct_cats_)
                                for p_i, p_name in enumerate(pert_nc)]
                _welch_jobs  = min(max_welch_workers, len(_welch_pairs))
                _welch_res_u = Parallel(n_jobs=_welch_jobs, backend="threading")(
                    delayed(_welch_u_pair)(ct_i, ct_name, p_i, p_name)
                    for ct_i, ct_name, p_i, p_name in _welch_pairs
                )
                group_csvs_u  = [(r[0], r[1], r[2]) for r in _welch_res_u if r is not None]
                group_data_u  = [(r[0], r[1], r[3], r[4]) for r in _welch_res_u if r is not None]

                T.start("A0_u_gene_weights")
                b_max_eff = hill_B_max_cfg
                if b_max_eff is None:
                    b_max_eff = float(cap_per_category) * (mask_alpha_target - 1.0)
                print(f"[loop] gene weights (u): W_max={mask_alpha_target}, alpha={bonferroni_alpha_u}, "
                      f"n={hill_n}, B_max={b_max_eff:.0f}, breadth_norm={breadth_norm}, "
                      f"pair_mass_knee={pair_mass_knee}, pair_mass_gamma={pair_mass_gamma}, "
                      f"boost_profile={boost_profile}")
                _cgw_u = compute_gene_weights(
                    group_data_u,
                    n_genes_total=n_genes_total,
                    genes_arr=genes_arr,
                    alpha=bonferroni_alpha_u,
                    W_max=mask_alpha_target,
                    n_hill=hill_n,
                    B_max=b_max_eff,
                    iter_dir=iter_dir,
                    tag="u",
                    breadth_norm=breadth_norm,
                    breadth_w_threshold=breadth_w_threshold,
                    pair_mass_knee=pair_mass_knee,
                    pair_mass_gamma=pair_mass_gamma,
                    boost_profile=boost_profile,
                    boost_range=boost_range,
                    hump_center=hump_center,
                    hump_width=hump_width,
                    return_per_pair=_per_cat_w,
                )
                w_gene_u, boosts_u = _cgw_u[0], _cgw_u[1]
                per_pair_u = _cgw_u[2] if _per_cat_w else None
                # ABLATION (disable_boosts, default False): uniform sampling, no Gini boosts.
                if bool(getattr(cfg.probe, "disable_boosts", False)):
                    boosts_u = None
                    print("[loop] disable_boosts=True -> Gini sampling boosts OFF (uniform proportion sampling)")
                w_gene_u = _apply_weight_ablation(w_gene_u)   # random-weight ablation (no-op unless enabled)
                np.save(os.path.join(iter_dir, "recon_weights_u.npy"), w_gene_u)
                model.recon_weights = torch.from_numpy(w_gene_u).to(device)
                n_upw = int((w_gene_u > 1.0 + 1e-6).sum())
                print(f"[loop] gene weights (u): {n_upw} genes upweighted, "
                      f"w_mean={w_gene_u.mean():.2f}, w_max={w_gene_u.max():.2f}")

                T.start("A0_ae_init_train")
                train_loader = AELoader(
                    train_adata, batch_size=cfg.batch_size,
                    ct_key=cfg.cell_type_column, pert_key=pert_col,
                    base_sampling="proportion", boosts=boosts_u,
                    log_lib=_train_log_lib, counts_layer=_counts_layer,
                    emit_categories=_per_cat_w,
                )
                val_loader = train_loader if val_adata is train_adata else AELoader(
                    val_adata, batch_size=cfg.batch_size,
                    ct_key=cfg.cell_type_column, pert_key=pert_col,
                    base_sampling="proportion", boosts=boosts_u,
                    log_lib=_val_log_lib, counts_layer=_counts_layer,
                    emit_categories=_per_cat_w,
                )
                # Must come AFTER the loader: the row order is the loader's category order, and the
                # (G,) vector saved above stays on disk as the comparable diagnostic either way.
                if _per_cat_w:
                    model.recon_weights = _build_per_category_weights(
                        per_pair_u, train_loader, "u").to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=ae_lr, betas=ae_betas)
                scheduler = None
                if getattr(cfg, "optimizer", None) and getattr(cfg.optimizer, "scheduler", None):
                    scheduler = torch.optim.lr_scheduler.StepLR(
                        optimizer,
                        step_size=cfg.optimizer.scheduler.step_size,
                        gamma=cfg.optimizer.scheduler.gamma
                    )
                AE_train(
                    outdir=Path(iter_dir), model=model, optimizer=optimizer,
                    trainloader=train_loader, logger=logger,
                    n_iters=init_iters,
                    eval_freq=getattr(cfg.train_params, "eval_freq", 200),
                    logs_freq=getattr(cfg.train_params, "logs_freq", 100),
                    cache_freq=getattr(cfg.train_params, "cache_freq", 500),
                    logs_freq_heavy=getattr(cfg.train_params, "logs_freq_heavy", 100),
                    restore_path=None, validloader=val_loader,
                    scheduler=scheduler, device=device, tag=f"AE_INIT_iter{outer_idx}",
                )
                ft_path = os.path.join(iter_dir, "ae_model.pt")
                torch.save({"model_state": model.state_dict(),
                            # lib-size conditioning standardises log-library with the
                            # TRAIN split's mean/std. Without these in the checkpoint,
                            # encode/decode recompute them from whatever cells they are
                            # given and silently shift the decoder input.
                            "lib_mean": _lib_mean, "lib_std": _lib_std}, ft_path)
                print(f"[loop] saved AE (init, u-weighted) to: {ft_path}")
                del train_loader, val_loader, optimizer
                if scheduler is not None:
                    del scheduler
                gc.collect()
                torch.cuda.empty_cache()
                print("[loop] freed iter-1 AE loaders")

            # ============ (B) Encode latents once ============
            T.start("B_encode_latents") 
            print("[loop] encoding latents once…")
            _enc_src_tr = train_adata.layers[_counts_layer] if _counts_layer else train_adata.X
            Z_train_full = _encode_batched(model, _enc_src_tr, device)
            if val_adata is train_adata:
                # `use_all_as_train` (and the no-'val'-cells fallback) alias val to train,
                # so this encoded the SAME cells twice back to back -- and, because
                # train_adata is an AnnData *view*, materialised its .X a second time too.
                # `_encode_batched` runs under model.eval() + no_grad with no weight update
                # between the calls, so the second pass could only ever reproduce the first.
                # Measured cost of the duplicate on the 750,644-cell frozen file: ~49 min per
                # outer iteration. Guarded by `is`, so it is a strict no-op when the two
                # genuinely differ.
                Z_val_full = Z_train_full
            else:
                _enc_src_va = val_adata.layers[_counts_layer] if _counts_layer else val_adata.X
                Z_val_full = _encode_batched(model, _enc_src_va, device)
            # Held-out cells are encoded but never scored by the probe, so they carry no
            # OOF posterior. They are appended to the saved latents below with NaN.
            if held_adata.n_obs:
                _enc_src_ho = (held_adata.layers[_counts_layer] if _counts_layer
                               else held_adata.X)
                Z_held_full = _encode_batched(model, _enc_src_ho, device)
            else:
                Z_held_full = None

            pert_train = train_adata.obs[pert_col].values.astype(object)
            pert_val   = val_adata.obs[pert_col].values.astype(object)
            ct_train   = train_adata.obs[ct_col].astype(str).values
            ct_val     = val_adata.obs[ct_col].astype(str).values
            n_tr, n_va = train_adata.n_obs, val_adata.n_obs

            # Save u-based AE latents (before r-based finetuning) in iter 1
            if outer_idx == 1:
                T.start("B_save_u_init_h5ad") 
                # Guard against listing the same cells twice: val_adata IS train_adata
                # whenever use_all_as_train is set or no 'val' level exists.
                if val_adata is train_adata:
                    _Zs_u, _obss_u = [Z_train_full], [train_adata.obs.copy()]
                else:
                    _Zs_u = [Z_train_full, Z_val_full]
                    _obss_u = [train_adata.obs.copy(), val_adata.obs.copy()]
                if Z_held_full is not None:
                    _Zs_u.append(Z_held_full)
                    _obss_u.append(held_adata.obs.copy())
                _Z_all_u = np.vstack(_Zs_u)
                _obs_u   = pd.concat(_obss_u, axis=0)
                _obs_u["posterior"] = np.float32(0.0)   # no classifier run yet
                _var_u   = pd.DataFrame(index=[f"LD{i+1}" for i in range(Z_train_full.shape[1])])
                _enc_u   = sc.AnnData(X=_Z_all_u, obs=_obs_u, var=_var_u)
                _enc_u.uns["probe"] = {"scheme": "u-based AE (pre-r-finetune)", "outer_idx": 1}
                _u_path  = os.path.join(iter_dir, f"encoded_cells_{cfg.task_name}__all_u_init.h5ad")
                _enc_u.write(_u_path)
                print(f"[loop] saved u-init encoded latents: {_u_path}")

            # ============ (C) Per-(CT×pert): calibrate π on fold 0, OOF on all folds ============
            T.start("C_clf_batched")
            ctpert_keys = [(ct, p) for ct in ct_cats_ for p in pert_nc]

            print(f"[loop] GPU-batched OOF+calibration for "
                  f"{len(ctpert_keys)} pairs (K={oof_k})…")

            # Optional probe input rescaling (off by default).  Feed SCALED copies to the
            # classifier; keep Z_train_full/Z_val_full unscaled for the saved latent h5ads.
            _Zc_tr, _Zc_va = Z_train_full, Z_val_full
            if _clf_scale_on:
                _s = latent_global_scale(Z_train_full, _clf_scale_tgt)
                _Zc_tr = (Z_train_full * _s).astype(np.float32)
                _Zc_va = (Z_val_full   * _s).astype(np.float32)
                _cur = float(np.std(Z_train_full, axis=0).mean())
                print(f"[loop] clf_input_scale ON: native std={_cur:.4f} → target "
                      f"{_clf_scale_tgt:.4f} (scalar={_s:.4f})")

            clf_t0 = time.time()
            batched_result = run_batched_clf_pipeline(
                Z_train_full=_Zc_tr,
                u_train=u_train,
                pert_train=pert_train,
                ct_train=ct_train,
                ctrl_cond=ctrl_cond,
                ct_cats=ct_cats_,
                pert_nc=pert_nc,
                latent_dim=latent_dim,
                hidden_dim=getattr(cfg.probe, "hidden", [128])[0],
                dropout=getattr(cfg.probe, "dropout", 0.1),
                lr=getattr(cfg.probe, "lr", 1e-4),
                weight_decay=getattr(cfg.probe, "weight_decay", 0.0),
                clf_iters=getattr(cfg.probe, "clf_iters", 500),
                batch_size=cfg.batch_size,
                clf_tau=clf_tau,
                init_pi=init_pi,
                ctrl_threshold=ctrl_threshold,
                oof_k=oof_k,
                grad_clip=gradient_clip,
                clamp_eps=getattr(cfg.probe, "pu_clamp_eps", 1e-4),
                seed=cfg.seed or 0,
                device=device,
                Z_val_full=_Zc_va,
                u_val=u_val,
                pert_val=pert_val,
                ct_val=ct_val,
            )
            print(f"[loop] classifier phase done in {(time.time()-clf_t0)/60:.1f} min.")

            T.start("C_clf_result_assembly")
            r_oof_by_ctpert     = batched_result["r_oof_by_ctpert"]
            val_preds_by_ctpert = batched_result["val_preds_by_ctpert"]
            pi_star_by_ctpert   = {
                (r["ct"], r["pert"]): r["pi_star"]
                for r in batched_result["results_list"]
            }

            # Build list of pairs that have r_oof posteriors
            all_ctpert_pairs = [
                (ct_i, ct_name, p_i, p_name)
                for ct_i, ct_name in enumerate(ct_cats_)
                for p_i, p_name in enumerate(pert_nc)
                if (ct_name, p_name) in r_oof_by_ctpert
            ]

            if not all_ctpert_pairs:
                print("[loop][warn] No CT×pert pairs with r_oof; skipping.")
                break

            # ============ (E) Weighted Welch with r_oof ============
            T.start("E_r_welch_tests")       
            print(f"[loop] running r_oof-weighted Welch ({welch_ctrl_mode} ctrl) "
                  f"for {len(all_ctpert_pairs)} pairs…")
            _X_sp = train_adata.X   # sparse view; densified per-pair inside _group_stats_sparse

            def _welch_r_pair(ct_i, ct_name, p_i, p_name):
                key = (ct_name, p_name)
                r_oof = r_oof_by_ctpert.get(key)
                if r_oof is None:
                    return None
                g_id            = ct_i * n_pert_nc + p_i
                group_mask_tr   = (group_ctpert_train == g_id)
                ctrl_mask_ct_tr = ((train_adata.obs[pert_col].values == ctrl_cond)
                                   & (ct_idx_train == ct_i))
                ctrl_r = r_oof[ctrl_mask_ct_tr] if welch_ctrl_mode == "r_matched" else None
                res = welch._group_stats_sparse(r_oof, _X_sp, group_mask_tr, ctrl_mask_ct_tr,
                                                ctrl_r=ctrl_r)
                if res is None:
                    return None
                delta_, t, df, p, q, n_pos_eff, n_ctrl = res
                _write_group_table("r_oof_train", ct_name, p_name, delta_, t, df, p, q,
                                   n_pos_eff, n_ctrl, iter_dir=iter_dir, genes_arr=genes_arr)
                _safe_ct   = ct_name.replace("/", "-")
                _safe_pert = p_name.replace("/", "-")
                return (ct_name, p_name,
                        os.path.join(iter_dir, f"meanstd_r_oof_train_{_safe_ct}__{_safe_pert}.csv"),
                        int(group_mask_tr.sum()),
                        genes_arr, p)

            _welch_jobs = min(max_welch_workers, len(all_ctpert_pairs))
            _welch_res_r = Parallel(n_jobs=_welch_jobs, backend="threading")(
                delayed(_welch_r_pair)(ct_i, ct_name, p_i, p_name)
                for (ct_i, ct_name, p_i, p_name) in all_ctpert_pairs
            )
            group_csvs = [(r[0], r[1], r[2]) for r in _welch_res_r if r is not None]
            used_pairs = [(r[0], r[1], r[3]) for r in _welch_res_r if r is not None]
            group_data = [(r[0], r[1], r[4], r[5]) for r in _welch_res_r if r is not None]

            with open(os.path.join(iter_dir, "welch_train_used_pairs.csv"), "w") as f:
                f.write("ct,pert,n_cells_group\n")
                for ct_name, p_name, n_cells in used_pairs:
                    f.write(f"{ct_name},{p_name},{n_cells}\n")

            if not group_csvs:
                print("[loop][warn] No Welch stats found; skipping.")
                break

            # ============ (F) Gene weights from Welch p-values ============
            T.start("F_gene_weights")
            b_max_eff = hill_B_max_cfg
            if b_max_eff is None:
                b_max_eff = float(cap_per_category) * (mask_alpha_target - 1.0)
            print(f"[loop] gene weights (r): W_max={mask_alpha_target}, alpha={bonferroni_alpha_r}, "
                  f"n={hill_n}, B_max={b_max_eff:.0f}, breadth_norm={breadth_norm}, "
                      f"pair_mass_knee={pair_mass_knee}, pair_mass_gamma={pair_mass_gamma}, "
                      f"boost_profile={boost_profile}")

            _cgw = compute_gene_weights(
                group_data,
                n_genes_total=n_genes_total,
                genes_arr=genes_arr,
                alpha=bonferroni_alpha_r,
                W_max=mask_alpha_target,
                n_hill=hill_n,
                B_max=b_max_eff,
                iter_dir=iter_dir,
                tag="r_oof_train",
                breadth_norm=breadth_norm,
                breadth_w_threshold=breadth_w_threshold,
                pair_mass_knee=pair_mass_knee,
                pair_mass_gamma=pair_mass_gamma,
                boost_profile=boost_profile,
                boost_range=boost_range,
                hump_center=hump_center,
                hump_width=hump_width,
                return_per_pair=_per_cat_w,
            )
            w_gene, boosts = _cgw[0], _cgw[1]
            per_pair_r = _cgw[2] if _per_cat_w else None

            # ABLATION (disable_boosts, default False): drop the Gini concentration
            # sampling boosts -> uniform proportion sampling. Tests whether the 5x
            # oversampling of strong/specific pairs under-emphasises weak perturbations.
            if bool(getattr(cfg.probe, "disable_boosts", False)):
                boosts = None
                print("[loop] disable_boosts=True -> Gini sampling boosts OFF (uniform proportion sampling)")

            w_gene = _apply_weight_ablation(w_gene)   # random-weight ablation (no-op unless enabled)

            np.save(os.path.join(iter_dir, "recon_weights.npy"), w_gene)
            model.recon_weights = torch.from_numpy(w_gene).to(device)

            n_upw = int((w_gene > 1.0 + 1e-6).sum())
            w_mean = float(w_gene.mean())
            w_max_v = float(w_gene.max())
            print(f"[loop] gene weights: {n_upw} genes upweighted, "
                  f"w_mean={w_mean:.2f}, w_max={w_max_v:.2f}")

            # ============ (G) Continue AE with updated weights ============
            T.start("G_ae_finetune")
            for p_ in model.parameters():
                p_.requires_grad_(True)
            model.train()

            train_loader = AELoader(
                train_adata, batch_size=cfg.batch_size,
                ct_key=cfg.cell_type_column, pert_key=pert_col,
                base_sampling="proportion", boosts=boosts,
                log_lib=_train_log_lib, counts_layer=_counts_layer,
                emit_categories=_per_cat_w,
            )
            val_loader = train_loader if val_adata is train_adata else AELoader(
                val_adata, batch_size=cfg.batch_size,
                ct_key=cfg.cell_type_column, pert_key=pert_col,
                base_sampling="proportion", boosts=boosts,
                log_lib=_val_log_lib, counts_layer=_counts_layer,
                emit_categories=_per_cat_w,
            )
            # After the loader, so the matrix rows follow the loader's category order. The (G,)
            # max-aggregated vector is still saved above, so the two schemes stay comparable.
            if _per_cat_w:
                model.recon_weights = _build_per_category_weights(
                    per_pair_r, train_loader, "r_oof_train").to(device)

            optimizer = torch.optim.Adam(model.parameters(), lr=ae_lr, betas=ae_betas)
            scheduler = None
            if getattr(cfg, "optimizer", None) and getattr(cfg.optimizer, "scheduler", None):
                scheduler = torch.optim.lr_scheduler.StepLR(
                    optimizer,
                    step_size=cfg.optimizer.scheduler.step_size,
                    gamma=cfg.optimizer.scheduler.gamma
                )

            AE_train(
                outdir=Path(iter_dir), model=model, optimizer=optimizer,
                trainloader=train_loader, logger=logger,
                n_iters=cont_iters,
                eval_freq=getattr(cfg.train_params, "eval_freq", 200),
                logs_freq=getattr(cfg.train_params, "logs_freq", 100),
                cache_freq=getattr(cfg.train_params, "cache_freq", 500),
                logs_freq_heavy=getattr(cfg.train_params, "logs_freq_heavy", 100),
                restore_path=None, validloader=val_loader,
                scheduler=scheduler, device=device, tag=f"AE_CONT_iter{outer_idx}",
            )
            ft_path = os.path.join(iter_dir, "finetuned_model.pt")
            torch.save({"model_state": model.state_dict(),
                            # lib-size conditioning standardises log-library with the
                            # TRAIN split's mean/std. Without these in the checkpoint,
                            # encode/decode recompute them from whatever cells they are
                            # given and silently shift the decoder input.
                            "lib_mean": _lib_mean, "lib_std": _lib_std}, ft_path)
            print(f"[loop] saved fine-tuned AE to: {ft_path}")
            del train_loader, val_loader, optimizer
            if scheduler is not None:
                del scheduler
            gc.collect()
            torch.cuda.empty_cache()
            print("[loop] freed cont AE loaders")

            # --- tau decay ---
            tau_min = 0.125 * tau_decay_factor  # stop decaying at small values
            if abs(clf_tau) > tau_min:
                clf_tau = clf_tau * tau_decay_factor
                print(f"[loop] tau decayed to {clf_tau:.4f}")
            else:
                clf_tau = 0.0
                print(f"[loop] tau zeroed (was ≤ {tau_min:.4f})")

            # ============ Save encoded .h5ad with posteriors ============
            T.start("H_posterior_assembly")  
            print("[loop] assembling posteriors for saving…")

            r_train_all = np.zeros(n_tr, dtype=np.float32)
            ctrl_acc_tr = np.zeros(n_tr, dtype=np.float32)
            ctrl_cnt_tr = np.zeros(n_tr, dtype=np.int32)

            for ct_name in ct_cats_:
                ctrl_mask_tr_ct = (pert_train == ctrl_cond) & (ct_train == ct_name)
                for p_name in pert_nc:
                    key = (ct_name, p_name)
                    r_oof = r_oof_by_ctpert.get(key, None)
                    if r_oof is None:
                        continue
                    pos_mask = (ct_train == ct_name) & (pert_train == p_name)
                    if np.any(pos_mask):
                        r_train_all[pos_mask] = r_oof[pos_mask]
                    if np.any(ctrl_mask_tr_ct):
                        ctrl_acc_tr[ctrl_mask_tr_ct] += r_oof[ctrl_mask_tr_ct]
                        ctrl_cnt_tr[ctrl_mask_tr_ct] += 1

            ctrl_mask_tr_global = (pert_train == ctrl_cond)
            if np.any(ctrl_mask_tr_global):
                valid = ctrl_cnt_tr > 0
                avg_tr = np.divide(ctrl_acc_tr, np.maximum(ctrl_cnt_tr, 1),
                                   out=np.zeros_like(ctrl_acc_tr), where=valid)
                r_train_all[ctrl_mask_tr_global] = avg_tr[ctrl_mask_tr_global]
            r_train_all = np.nan_to_num(r_train_all, nan=0.0, posinf=0.0, neginf=0.0)

            r_val_all = np.zeros(n_va, dtype=np.float32)
            ctrl_acc_va = np.zeros(n_va, dtype=np.float32)
            ctrl_cnt_va = np.zeros(n_va, dtype=np.int32)

            for ct_name in ct_cats_:
                for p_name in pert_nc:
                    info = val_preds_by_ctpert.get((ct_name, p_name), None)
                    if (info is None) or (info["idx_va"] is None) or (info["r_va"] is None):
                        continue
                    idx_va_sub = info["idx_va"]
                    is_pos_va = info["is_pos_va"]
                    r_va_sub = info["r_va"]
                    if np.any(is_pos_va):
                        r_val_all[idx_va_sub[is_pos_va]] = r_va_sub[is_pos_va]
                    if np.any(~is_pos_va):
                        cidx = idx_va_sub[~is_pos_va]
                        ctrl_acc_va[cidx] += r_va_sub[~is_pos_va]
                        ctrl_cnt_va[cidx] += 1

            ctrl_mask_va_global = (pert_val == ctrl_cond)
            if np.any(ctrl_mask_va_global):
                valid = ctrl_cnt_va > 0
                avg_va = np.divide(ctrl_acc_va, np.maximum(ctrl_cnt_va, 1),
                                   out=np.zeros_like(ctrl_acc_va), where=valid)
                r_val_all[ctrl_mask_va_global] = avg_va[ctrl_mask_va_global]
            r_val_all = np.nan_to_num(r_val_all, nan=0.0, posinf=0.0, neginf=0.0)

            T.start("H_save_h5ad")
            if _use_all_as_train or val_adata is train_adata:
                Z_all   = Z_train_full
                obs_all = train_adata.obs.copy()
                obs_all["posterior"] = r_train_all.astype(np.float32)
            else:
                Z_all   = np.vstack([Z_train_full, Z_val_full])
                obs_all = pd.concat([train_adata.obs.copy(), val_adata.obs.copy()], axis=0)
                obs_all["posterior"] = np.concatenate([r_train_all.astype(np.float32),
                                                       r_val_all.astype(np.float32)])
            if Z_held_full is not None:
                # NaN posterior, not 0: the probe never scored these cells, and 0 would
                # read as "confidently unperturbed".
                Z_all = np.vstack([Z_all, Z_held_full])
                _held_obs = held_adata.obs.copy()
                _held_obs["posterior"] = np.full(held_adata.n_obs, np.nan, dtype=np.float32)
                obs_all = pd.concat([obs_all, _held_obs], axis=0)
            enc_uns = {
                "scheme": "per-CT×pert OOF, Hill gene weighting + Gini boosts",
                "n_perts": int(len(pert_nc)),
                "n_cell_types": int(len(ct_cats_)),
                "outer_idx": int(outer_idx),
                "tau": float(clf_tau),
                "ctrl_threshold_VAL": float(ctrl_threshold),

                "oof_k_folds": int(oof_k),
                "ctrl_weight_mode": welch_ctrl_mode,
                "mask_alpha_target": float(mask_alpha_target),
            }
            var = pd.DataFrame(index=[f"LD{i+1}" for i in range(Z_train_full.shape[1])])
            encoded_all = sc.AnnData(X=Z_all, obs=obs_all, var=var)
            encoded_all.uns["probe"] = enc_uns
            enc_path_all = os.path.join(iter_dir, f"encoded_cells_{cfg.task_name}__all_iter{outer_idx}.h5ad")
            encoded_all.write(enc_path_all)
            print(f"[loop] wrote encoded latents + posteriors: {enc_path_all}")

            T.stop()                                                 # <--- TIMER
            T.summary()                                              # <--- TIMER
            # Also save timing to disk + wandb
            _timing_path = os.path.join(iter_dir, "timing_breakdown.txt")
            with open(_timing_path, "w") as _tf:
                total = sum(d for _, d in T.records)
                for name, dur in T.records:
                    pct = 100.0 * dur / total if total > 0 else 0
                    _tf.write(f"{name:40s} {dur:8.1f}s  ({pct:5.1f}%)\n")
                _tf.write(f"{'TOTAL':40s} {total:8.1f}s\n")
            if logger:
                for name, dur in T.records:
                    logger.log({f"timing/iter{outer_idx}/{name}": dur})

        print(f"[loop] done. All iteration outputs under: {stats_dir}")

    except Exception as e:
        tb = traceback.format_exc()
        print(tb)
        if logger:
            logger.log({"loop/error": tb})
    finally:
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
