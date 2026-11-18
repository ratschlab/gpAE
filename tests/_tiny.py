"""Shared helpers for the end-to-end tests: a tiny synthetic screen, experiment configs written by
gpAE's own config writer, and the environment the trainers run under in a subprocess.

Not a test module (no test_ prefix); the test files import it from this directory.
"""
import contextlib
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CELL_TYPES = ("CTA", "CTB")
PERTS = ("P1", "P2", "P3")
CTRL = "NT"
N_GENES = 60
N_PAIR, N_CTRL, N_SMALL = 90, 100, 40          # 'Psmall' (40 cells per cell type) fails min 76
N_KEPT = len(CELL_TYPES) * (N_CTRL + len(PERTS) * N_PAIR)   # cells left by the per-pair filter


def host_can_pin_memory() -> bool:
    """Whether torch can page-lock host memory here (needs CUDA or MPS; a CPU-only Linux host
    cannot). gpAE's AELoader pins by default; GPAE_PIN_HOST_MEMORY=0 turns that off without
    changing a value."""
    try:
        import torch
        return bool(torch.empty(1).pin_memory().is_pinned())
    except Exception:
        return False


def tiny_screen(path, seed=20261004, split=False, n_pair=N_PAIR):
    """A Perturb-seq-shaped h5ad: 2 cell types x (100 controls + 3 perturbations x n_pair cells +
    'Psmall' x 40 cells), 60 genes; odd-numbered arms shift 10 genes 3-fold. log1p-CP10K in .X, raw
    counts in .layers['counts'], the library size in obs['num_rna_umi']. split=True adds a
    train/val/test train_split (80/10/10); give it n_pair >= 120 so the arms keep >= 76 training
    cells."""
    import anndata as ad
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)
    base = rng.lognormal(mean=-1.0, sigma=1.2, size=N_GENES)
    base /= base.sum()
    rows, ct_l, pert_l = [], [], []
    for ct in CELL_TYPES:
        arms = {CTRL: N_CTRL, **{p: n_pair for p in PERTS}, "Psmall": N_SMALL}
        for k, (arm, n) in enumerate(arms.items()):
            mu = np.tile(base, (n, 1))
            if arm != CTRL and k % 2:
                mu[:, rng.choice(N_GENES, 10, replace=False)] *= 3.0
            mu /= mu.sum(axis=1, keepdims=True)
            lib = rng.lognormal(np.log(3000), 0.35, size=n)
            rows.append(rng.poisson(mu * lib[:, None] * rng.gamma(1 / 0.3, 0.3, size=(n, N_GENES)))
                        .astype(np.float32))
            ct_l += [ct] * n
            pert_l += [arm] * n
    counts = np.vstack(rows)
    n_cells = counts.shape[0]
    lib = counts.sum(axis=1).astype(np.float64)
    obs = pd.DataFrame({"cell_type": pd.Categorical(ct_l), "perturbation": pd.Categorical(pert_l),
                        "umi_rank_z": rng.normal(0, 1, n_cells).astype(np.float32), "num_rna_umi": lib,
                        "guide_id": pd.Categorical(pert_l)}, index=[f"cell{i:05d}" for i in range(n_cells)])
    if split:
        obs["train_split"] = rng.choice(["train", "val", "test"], size=n_cells, p=[0.8, 0.1, 0.1])
    adata = ad.AnnData(X=sp.csr_matrix(np.log1p(counts * (1e4 / lib[:, None])).astype(np.float32)), obs=obs,
                       var=pd.DataFrame(index=[f"G{i:03d}" for i in range(N_GENES)]))
    adata.layers["counts"] = sp.csr_matrix(counts)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path)
    return adata


def write_config(conf_dir, name, h5ad, backbone, refinement=False, use_all_as_train=True, **steps):
    """conf/experiment/<name>.yaml as `gpAE init --recipe default [--refinement on] --backbone <b>`
    writes it for the tiny screen (stats computed from the file), with explicit step counts
    (init_ae_iters / cont_ae_iters / unweighted_iters) so the runs take seconds."""
    from gpae.config import write_experiment_yaml
    from gpae.hyperparams import compute_dataset_stats, derive_all, resolve_recipe
    settings, overrides = resolve_recipe("default", {"refinement": refinement})
    st = compute_dataset_stats(h5ad_path=str(h5ad), ct_col="cell_type", pert_col="perturbation", ctrl=CTRL,
                               cell_types=list(CELL_TYPES), min_cells=settings["min_cells"])
    p = derive_all(st, budget_rule=settings["budget_rule"], cap_rule=settings["cap_rule"],
                   cap_fixed=settings["cap_fixed"], refinement=settings["refinement"])
    p.update(recipe="default", recipe_overrides=list(overrides), clf_tau=settings["clf_tau"])
    out = Path(conf_dir) / "experiment" / f"{name}.yaml"
    with contextlib.redirect_stdout(io.StringIO()):
        write_experiment_yaml(
            params=p, experiment_name=name, data_raw_path=str(h5ad), data_processed_dir=str(Path(h5ad).parent),
            data_processed_file_name=Path(h5ad).name, u_column="umi_rank_z", guide_column="guide_id",
            perturbation_column="perturbation", cell_types=list(CELL_TYPES), cell_type_column="cell_type",
            control_condition=CTRL, output_path=str(out), backbone=backbone, clf_tau=settings["clf_tau"],
            lib_size_column="num_rna_umi", use_all_as_train=use_all_as_train, **steps)
    return out


def subprocess_env(pythonpath=None, **extra):
    """The environment a trainer subprocess runs under: this checkout first on PYTHONPATH (or the
    given path), CPU only, one BLAS thread (identical arithmetic run to run), no W&B, no bytecode
    written into the trees under test, and unpinned loaders on a host that cannot pin."""
    env = dict(os.environ)
    env.update(PYTHONPATH=str(pythonpath or REPO), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", WANDB_MODE="disabled", WANDB_SILENT="true",
               PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", HYDRA_FULL_ERROR="1")
    env.pop("GPAE_ROOT", None)
    if not host_can_pin_memory():
        env["GPAE_PIN_HOST_MEMORY"] = "0"
    env.update({k: str(v) for k, v in extra.items()})
    return env


PY = sys.executable
