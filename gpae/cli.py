#!/usr/bin/env python
"""
gpAE CLI -- command-line interface for gpAE (gene-prioritized autoencoder).

Usage:
    gpAE init        --h5ad data.h5ad --cell-types A B C [--recipe default | legacy] [options]
    gpAE train       --experiment my_experiment [--unweighted | --mse] [--print-config] [options]
    gpAE encode      --experiment my_experiment [--checkpoint path/to/model.pt]
    gpAE encode-final --experiment my_experiment [--stats-dir <run_dir>/probe_loop_1/stats]
    gpAE decode      --latent z.h5ad --config conf/experiment/my_experiment.yaml \\
                     --checkpoint model.pt --out decoded.h5ad
    gpAE reconstruct --experiment my_experiment [--run N] [--checkpoint model.pt]
    gpAE info
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


# conf/ and scripts/ ship inside the package, so everything resolves from the installed
# location and an installed package needs no checkout. Every script's Hydra decorator uses
# config_path "../conf", which lands on gpae/conf.
_PKG = Path(__file__).resolve().parent


def _script(*parts: str) -> Path:
    """Absolute path to a packaged script, e.g. _script("train_gpae.py")."""
    return _PKG / "scripts" / Path(*parts)


def _user_conf_overrides() -> list:
    """Let Hydra see the user's own ./conf next to the packaged one.

    `gpAE init` writes conf/experiment/<name>.yaml into the working directory, but the
    scripts' config_path resolves to gpae/conf inside the install. Appending the user's
    conf/ to hydra.searchpath is what makes `experiment=<name>` resolve to the config
    they just generated; the packaged groups (paths, model, logger, ...) still come from
    the install. Returns nothing when there is no ./conf, so a bare run is unaffected.
    """
    user_conf = Path.cwd() / "conf"
    if user_conf.is_dir() and user_conf.resolve() != (_PKG / "conf").resolve():
        return [f"hydra.searchpath=[file://{user_conf.resolve()}]"]
    return []


def _held_out_cells(h5ad):
    """(levels of adata.obs['train_split'], number of cells not 'train'); (None, 0) when there is no
    such column or the file cannot be read."""
    try:
        import anndata as ad
        obs = ad.read_h5ad(h5ad, backed="r").obs
    except Exception as e:                                   # unreadable obs -> treated as no split
        print(f"[init] could not inspect train_split ({e}); assuming no split.")
        return None, 0
    if "train_split" not in obs.columns:
        return None, 0
    levels = sorted(set(obs["train_split"].astype(str)))
    return levels, int((obs["train_split"].astype(str) != "train").sum())


def _resolve_use_all_as_train(args) -> bool:
    """Decide whether held-out cells get folded into training.

    An explicit --use-all-as-train true / false always wins. Otherwise ('auto', the default):
      * --recipe default: true, so every cell of the data file trains. If the file carries a
        train_split with cells that are not 'train', they are trained on, and init says so and
        names the flag that keeps them out.
      * any other recipe (legacy): adata.obs['train_split'] is inspected; if it has any level
        other than 'train', the split is respected (false), so held-out cells never train.
    """
    from gpae.hyperparams import canonical_recipe
    if args.use_all_as_train != "auto":
        return args.use_all_as_train == "true"
    levels, n_held = _held_out_cells(args.h5ad)
    if canonical_recipe(getattr(args, "recipe", None)) == "default":
        if n_held:
            print(f"[init] --recipe default trains on every cell (use_all_as_train: true). "
                  f"train_split has levels {levels}: these {n_held} cells that are not 'train' WILL be "
                  f"trained on. Pass --use-all-as-train false to keep them out of training.")
        return True
    if not n_held:
        return True
    print(f"[init] found train_split with levels {levels}: {n_held} cells are not 'train'. "
          f"Writing use_all_as_train: false so they stay out of training. "
          f"Override with --use-all-as-train true.")
    return False


# ---------------------------------------------------------------------------
# gpAE init
# ---------------------------------------------------------------------------

def _resolve_init_args(p_init, args) -> None:
    """Resolve the recipe-controlled settings of `gpAE init` in place.

    --budget-rule / --cap-rule / --cap-fixed / --refinement / --min-cells / --clf-tau default to
    None: each becomes the value of the recipe (--recipe, default "default": taper, fixed cap 100,
    refinement off, 76, 0.0; "legacy": taper, legacy cap, no refinement setting, 75, 0.0); an
    explicit flag always wins and is recorded (args.recipe_overrides) for the YAML header.
    --cap-fixed is the parameter of the fixed cap rule: refused when the resolved rule is legacy (it
    would be silently ignored) and when < 1. --backbone mse (the step-matched MSE-AE baseline,
    trained with `gpAE train --mse`) is refused under --recipe legacy: its training length is
    defined by the final model of a recipe with a refinement setting.
    """
    from gpae.hyperparams import RECIPE_KEYS, RECIPES, resolve_recipe
    if args.backbone == "mse" and RECIPES[args.recipe]["refinement"] is None:
        p_init.error(f"--backbone mse is not available with --recipe {args.recipe} (the "
                     "step-matched MSE-AE baseline, whose n_iters the final model of --recipe default "
                     "defines; train it with `gpAE train --mse`)")
    explicit = {k: getattr(args, k) for k in RECIPE_KEYS if getattr(args, k) is not None}
    if "refinement" in explicit:
        explicit["refinement"] = explicit["refinement"] == "on"
    try:
        settings, overrides = resolve_recipe(args.recipe, explicit)
    except ValueError as e:
        p_init.error(str(e))
    for k, v in settings.items():
        setattr(args, k, v)
    args.recipe_overrides = overrides


def cmd_init(args):
    """Auto-derive hyperparameters and generate experiment config from an h5ad."""

    from gpae.hyperparams import compute_dataset_stats, derive_all, print_summary
    from gpae.config import write_experiment_yaml

    # Compute dataset statistics
    stats = compute_dataset_stats(
        h5ad_path=args.h5ad,
        ct_col=args.cell_type_column,
        pert_col=args.perturbation_column,
        ctrl=args.control_condition,
        cell_types=args.cell_types,
        min_cells=args.min_cells,
    )

    # use_all_as_train: true under --recipe default (every cell trains); under --recipe legacy
    # a train_split with held-out cells is respected. See _resolve_use_all_as_train.
    _use_all = _resolve_use_all_as_train(args)

    # Derive parameters (training budget B from hyperparams.scvi_equivalent_iters; --budget-rule
    # taper [both recipes] shrinks it for large N, legacy does not; --cap-rule fixed
    # [--recipe default] gives every dataset the same cap, --cap-fixed; legacy [--recipe legacy]
    # keeps the data-dependent 50/15 weight cap)
    params = derive_all(stats, batch_size=args.batch_size, budget_scale=args.budget_scale,
                        budget_rule=args.budget_rule, budget_taper_n=args.budget_taper_n,
                        cap_rule=args.cap_rule, cap_fixed=args.cap_fixed,
                        refinement=args.refinement)
    if args.refinement is not None:
        # recipe / --refinement path only: named in the summary and the YAML header
        params.update(recipe=args.recipe, recipe_overrides=list(args.recipe_overrides),
                      clf_tau=args.clf_tau)

    # Print summary
    print_summary(stats, params)

    # Determine output paths
    exp_name = args.name
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = Path.cwd() / "conf" / "experiment"

    exp_yaml = out_dir / f"{exp_name}.yaml"

    # Write experiment YAML
    raw_path = args.data_raw_path or args.h5ad
    proc_dir = args.data_processed_dir or str(Path(args.h5ad).parent)
    proc_fname = args.data_processed_file_name or Path(args.h5ad).name

    write_experiment_yaml(
        params=params,
        experiment_name=exp_name,
        data_raw_path=raw_path,
        data_processed_dir=proc_dir,
        data_processed_file_name=proc_fname,
        u_column=args.u_column,
        guide_column=args.guide_column,
        perturbation_column=args.perturbation_column,
        cell_types=args.cell_types,
        cell_type_column=args.cell_type_column,
        control_condition=args.control_condition,
        output_path=str(exp_yaml),
        backbone=args.backbone,
        clf_tau=args.clf_tau,
        lib_size_conditioning=args.lib_size_conditioning,
        lib_size_column=args.lib_size_column,
        init_ae_iters=args.init_ae_iters,
        cont_ae_iters=args.cont_ae_iters,
        unweighted_iters=args.unweighted_iters,
        use_all_as_train=_use_all,
    )

    # Print next steps
    print("\n" + "=" * 60)
    print("  NEXT STEPS")
    print("=" * 60)
    print(f"\n  1. Review the generated config:")
    print(f"       {exp_yaml}")
    if args.backbone == "mse":
        print(f"\n  2. Train the MSE-AE baseline (one unweighted MSE autoencoder):")
        print(f"       gpAE train --mse --experiment {exp_name}")
    else:
        print(f"\n  2. Train the gene-weighted pipeline:")
        print(f"       gpAE train --experiment {exp_name}")
    print(f"\n  Hydra resolves experiment= against ./conf/experiment, so run from the")
    print(f"  directory holding the conf/ tree that `gpAE init` just wrote.")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# gpAE train
# ---------------------------------------------------------------------------

# The script behind each `gpAE train` mode, and the root Hydra config it composes.
_TRAINERS = {
    "gpae": ("train_gpae.py", "train_pipeline"),
    "unweighted": ("train_unweighted.py", "train_pipeline"),
    "mse": ("train_mse.py", "train_AE"),
}


def _train_mode(args) -> str:
    if getattr(args, "mse", False):
        return "mse"
    return "unweighted" if getattr(args, "unweighted", False) else "gpae"


def _compose_job_config(config_name, overrides):
    """The job config a packaged script composes from `overrides`, without running it.

    Hydra's own composition of gpae/conf/<config_name>.yaml with `${hydra:runtime.cwd}` bound to
    the current directory, as a real run binds it, and the `hydra` node removed -- what the
    script's `--cfg job` prints. Imports hydra and omegaconf only (no torch, no data), so it is
    cheap enough for a machine without a GPU. tests/test_print_config.py checks that the printout
    equals the trainer script's own `--cfg job --resolve`.
    """
    from hydra import compose, initialize_config_dir
    from hydra.core.hydra_config import HydraConfig
    from omegaconf import open_dict

    with initialize_config_dir(config_dir=str(_PKG / "conf"), version_base=None):
        cfg = compose(config_name=config_name, overrides=list(overrides), return_hydra_config=True)
    with open_dict(cfg):
        cfg.hydra.runtime.cwd = os.getcwd()
    HydraConfig.instance().set_config(cfg)
    with open_dict(cfg):
        del cfg["hydra"]
    return cfg


def cmd_train(args):
    """Run the gpAE pipeline, the unweighted ablation, or the MSE-AE baseline."""

    # The pipeline and --unweighted read the same Hydra config (conf/train_pipeline.yaml) with the
    # same overrides, so --unweighted only swaps which script is launched; train_unweighted.py
    # branches internally on model.backbone, so it covers hurdle_crps and nb_vae alike. --mse
    # launches the MSE-AE trainer, which composes conf/train_AE.yaml; its experiment config is
    # the one `gpAE init --backbone mse` writes under the default recipe.
    name, config_name = _TRAINERS[_train_mode(args)]
    script = _script(name)
    if not script.exists():
        print(f"Error: Training script not found at {script}", file=sys.stderr)
        sys.exit(1)

    # Build Hydra override args
    hydra_args = [f"experiment={args.experiment}"]
    if args.seed is not None:
        hydra_args.append(f"seed={args.seed}")
    if args.run is not None:
        hydra_args.append(f"run={args.run}")

    # Pass through any extra Hydra overrides
    hydra_args.extend(_user_conf_overrides())
    hydra_args.extend(args.overrides)

    if getattr(args, "print_config", False):
        # The resolved config this exact command would train with, then stop: nothing is trained.
        from omegaconf import OmegaConf
        print(OmegaConf.to_yaml(_compose_job_config(config_name, hydra_args), resolve=True), end="")
        sys.exit(0)

    cmd = [sys.executable, str(script)] + hydra_args
    print(f"[gpAE] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


# ---------------------------------------------------------------------------
# gpAE encode
# ---------------------------------------------------------------------------

def cmd_encode(args):
    """Encode cells using a trained AE checkpoint."""

    script = _script("encode.py")
    if not script.exists():
        print(f"Error: Encode script not found at {script}", file=sys.stderr)
        sys.exit(1)

    hydra_args = [f"experiment={args.experiment}"]
    if args.checkpoint:
        hydra_args.append(f"checkpoint={args.checkpoint}")
    hydra_args.extend(_user_conf_overrides())
    hydra_args.extend(args.overrides)

    cmd = [sys.executable, str(script)] + hydra_args
    print(f"[gpAE] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


# ---------------------------------------------------------------------------
# gpAE encode-final
# ---------------------------------------------------------------------------

_LATENT_SUFFIX = re.compile(r"^(?P<stem>.+)__all_iter(?P<n>\d+)\.h5ad$")


def _final_model_files(stats_dir, iteration=None) -> dict:
    """The files `gpAE encode-final` reads and writes for one optional-refinement run.

    A run encodes the START of each outer iteration -- all_iterN is the model after continuation
    N-1, iter_{N-1}/finetuned_model.pt -- and then trains continuation N, so the last iteration's
    iter_N/finetuned_model.pt (the final model) is trained but never encoded. Returns the anchor
    checkpoint (iter_{N-1}), the stored latent it must reproduce (iter_N/<stem>__all_iterN.h5ad),
    the final checkpoint (iter_N), and two outputs next to the stored latent:
    <stem>__final_model.h5ad and <stem>__after_cont{N-1}_reencode.h5ad. N is `iteration`, or the
    last iter_N holding a finetuned_model.pt; it must be >= 2.
    """
    stats_dir = Path(stats_dir)
    done = sorted(int(p.parent.name.split("_")[1]) for p in stats_dir.glob("iter_*/finetuned_model.pt")
                  if p.parent.name.split("_")[1].isdigit())
    if not done:
        raise SystemExit(f"[encode-final] no iter_*/finetuned_model.pt under {stats_dir}")
    n = done[-1] if iteration is None else int(iteration)
    if n < 2:
        raise SystemExit(
            f"[encode-final] iteration {n}: a one-iteration run has no un-encoded final model to anchor "
            f"(under the recipe's no-refinement arm, cont_ae_iters 0, its all_iter1 latent already is "
            f"the final model). encode-final is for refinement runs (max_outer_iters >= 2).")
    it_dir, prev_dir = stats_dir / f"iter_{n}", stats_dir / f"iter_{n - 1}"
    latents = [p for p in sorted(it_dir.glob(f"*__all_iter{n}.h5ad")) if _LATENT_SUFFIX.match(p.name)]
    if len(latents) != 1:
        raise SystemExit(f"[encode-final] expected exactly one *__all_iter{n}.h5ad in {it_dir}, "
                         f"found {[p.name for p in latents] or 'none'}")
    stem = _LATENT_SUFFIX.match(latents[0].name).group("stem")
    files = {"iteration": n,
             "anchor_ckpt": prev_dir / "finetuned_model.pt",
             "anchor_latent": latents[0],
             "new_ckpt": it_dir / "finetuned_model.pt",
             "out": it_dir / f"{stem}__final_model.h5ad",
             "anchor_out": it_dir / f"{stem}__after_cont{n - 1}_reencode.h5ad"}
    for k in ("anchor_ckpt", "anchor_latent", "new_ckpt"):
        if not files[k].is_file():
            raise SystemExit(f"[encode-final] input missing: {files[k]}")
    return files


def cmd_encode_final(args):
    """Encode an optional-refinement run's final model, behind the bitwise anchor."""

    script = _script("encode_final.py")
    if not script.exists():
        print(f"Error: encode-final script not found at {script}", file=sys.stderr)
        sys.exit(1)

    base = [f"experiment={args.experiment}"]
    if args.run is not None:
        base.append(f"run={args.run}")
    base.extend(_user_conf_overrides())
    base.extend(args.overrides)

    if args.stats_dir is not None:
        stats_dir = Path(args.stats_dir)
    else:
        # Where `gpAE train --experiment <same> [same overrides]` wrote the run: train_gpae.py's
        # paths.output_dir (results/<logger.wandb_config.name>, NOT <task_name>) / probe_loop_<run>/stats.
        cfg = _compose_job_config("train_pipeline", base)
        stats_dir = Path(str(cfg.paths.output_dir).replace("/modelling/", "/modelling_AE/")) \
            / f"probe_loop_{cfg.run}" / "stats"
    files = _final_model_files(stats_dir, args.iteration)
    out = args.out or str(files["out"])
    anchor_out = args.anchor_out or str(files["anchor_out"])

    hydra_args = base + [f"+enc.anchor_ckpt={files['anchor_ckpt']}",
                         f"+enc.anchor_latent={files['anchor_latent']}",
                         f"+enc.new_ckpt={files['new_ckpt']}",
                         f"+enc.out_h5ad={out}", f"+enc.anchor_out_h5ad={anchor_out}",
                         f"+enc.iteration={files['iteration']}"]
    if args.allow_cpu:
        hydra_args.append("+enc.allow_cpu=true")
    env = dict(os.environ)
    if args.anchor_tol is not None:
        env["ENC_ANCHOR_TOL"] = repr(float(args.anchor_tol))

    cmd = [sys.executable, str(script)] + hydra_args
    print(f"[gpAE] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, env=env)
    sys.exit(result.returncode)


# ---------------------------------------------------------------------------
# gpAE decode
# ---------------------------------------------------------------------------

def cmd_decode(args):
    """Decode a latent back to gene expression."""
    from gpae.scripts.decode import main as decode_main

    argv = ["--latent", args.latent, "--config", args.config,
            "--checkpoint", args.checkpoint, "--out", args.out,
            "--library", args.library, "--recon-strategy", args.recon_strategy,
            "--zero-gate", args.zero_gate]
    if args.reference:
        argv += ["--reference", args.reference]
    if args.n_genes:
        argv += ["--n-genes", str(args.n_genes)]
    decode_main(argv)


# ---------------------------------------------------------------------------
# gpAE reconstruct
# ---------------------------------------------------------------------------

def cmd_reconstruct(args):
    """Reconstruct gene expression from trained checkpoints."""

    script = _script("reconstruct.py")
    if not script.exists():
        print(f"Error: Reconstruction script not found at {script}", file=sys.stderr)
        sys.exit(1)

    # conf/reconstruct_gex.yaml declares `experiment: ???`; the experiment carries the data
    # wiring and the filtering (cell types, min_cells_per_ctpert, use_all_as_train) that has
    # to match the training run for the reconstruction to be comparable.
    hydra_args = [f"experiment={args.experiment}"]
    if args.run is not None:
        hydra_args.append(f"run={args.run}")
    if args.checkpoint is not None:
        hydra_args.append(f"reconstruct.checkpoint_path={args.checkpoint}")
    if args.stage_name is not None:
        hydra_args.append(f"reconstruct.stage_name={args.stage_name}")
    if args.recon_strategy is not None:
        hydra_args.append(f"reconstruct.recon_strategy={args.recon_strategy}")
    if getattr(args, "sample_latent", False):
        hydra_args.append("reconstruct.sample_latent=true")

    hydra_args.extend(_user_conf_overrides())
    hydra_args.extend(args.overrides)

    cmd = [sys.executable, str(script)] + hydra_args
    print(f"[gpAE] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


# ---------------------------------------------------------------------------
# gpAE info
# ---------------------------------------------------------------------------

def cmd_info(args):
    """Print environment and version information."""
    from gpae import __version__

    root = _PKG

    print(f"gpAE version:  {__version__}")
    print(f"Package install:    {root}")
    print(f"Python:             {sys.executable}")
    print(f"Python version:     {sys.version.split()[0]}")

    try:
        import torch
        print(f"PyTorch:            {torch.__version__}")
        cuda = torch.cuda.is_available()
        print(f"CUDA available:     {cuda}")
        if cuda:
            print(f"GPU:                {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("PyTorch:            NOT INSTALLED")

    from importlib.metadata import version as pkg_version
    for pkg_name in ("scanpy", "anndata"):
        try:
            print(f"{pkg_name:20s}{pkg_version(pkg_name)}")
        except Exception:
            print(f"{pkg_name:20s}NOT INSTALLED")

    # List the user's OWN experiment configs. `gpAE init` writes into ./conf/experiment,
    # so looking inside the install would only ever show the shipped template.
    conf = Path.cwd() / "conf" / "experiment"
    experiments = [p for p in sorted(conf.glob("*.yaml")) if p.name != "template.yaml"] \
        if conf.is_dir() else []
    print(f"\nExperiments in ./conf/experiment ({len(experiments)}):")
    for exp in experiments:
        print(f"  - {exp.stem}")
    if not experiments:
        print("  (none -- run `gpAE init` here, or cd to the directory holding your conf/)")


# ---------------------------------------------------------------------------
# Main parser
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        prog="gpAE",
        description="gpAE (gene-prioritized autoencoder): perturbation-aware representation "
                    "learning for single-cell CRISPR screens.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Quick start (run every command from the same directory):
  1. Write an experiment config from your data, with the default recipe
     (--recipe legacy writes the legacy recipe's settings instead):
       gpAE init --h5ad data.h5ad \\
           --cell-type-column cell_type --perturbation-column perturbation \\
           --guide-column perturbation \\
           --control-condition control --cell-types TypeA TypeB TypeC \\
           --name my_experiment
     --guide-column: the per-guide label column, or the perturbation column when the
     data have none. The default backbone (hurdle_crps) conditions on library size:
     .obs needs num_rna_umi, ncounts, n_counts or total_counts, or .layers['counts']
     must hold raw counts (name another column with --lib-size-column).

  2. Train gpAE:
       gpAE train --experiment my_experiment

     ...or the unweighted ablation on the same config:
       gpAE train --unweighted --experiment my_experiment

     ...or the MSE-AE baseline, on a config from `gpAE init --backbone mse`:
       gpAE train --mse --experiment my_mse_experiment

     (--print-config prints the resolved config any of these would train with, and exits)

  3. Training writes the latent, with each cell's pseudo-posterior, to
       <iter1>/encoded_cells_my_experiment__all_iter1.h5ad
     where <iter1> is <paths.root_dir>/results/my_experiment/probe_loop_1/stats/iter_1
     (paths.root_dir defaults to the directory you launch from). Decode it, or an
     edited copy, back to expression:
       gpAE decode --latent <iter1>/encoded_cells_my_experiment__all_iter1.h5ad \\
           --config conf/experiment/my_experiment.yaml \\
           --checkpoint <iter1>/finetuned_model.pt --out decoded.h5ad

  4. Check the environment:
       gpAE info
""",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # --- init ---
    p_init = subparsers.add_parser(
        "init",
        help="Auto-derive hyperparameters and generate experiment config from h5ad",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_init.add_argument("--h5ad", required=True,
                        help="Path to the h5ad file")
    p_init.add_argument("--cell-type-column", dest="cell_type_column", required=True,
                        help="Column in adata.obs for cell types")
    p_init.add_argument("--perturbation-column", dest="perturbation_column", required=True,
                        help="Column in adata.obs for perturbation labels")
    p_init.add_argument("--control-condition", dest="control_condition", required=True,
                        help="Label for the control condition (e.g. 'control', 'NT')")
    p_init.add_argument("--cell-types", dest="cell_types", nargs="+", required=True,
                        help="Cell types of interest")
    p_init.add_argument("--name", default="auto_experiment",
                        help="Experiment name (used for config filenames, default: auto_experiment)")
    p_init.add_argument("--min-cells", dest="min_cells", type=int, default=None,
                        help="Minimum cells per (CT, pert) pair (default: the recipe's; 76 under "
                             "'default', 75 under 'legacy')")
    p_init.add_argument("--output-dir", dest="output_dir", default=None,
                        help="Output directory for experiment YAML (default: conf/experiment/)")
    p_init.add_argument("--data-raw-path", dest="data_raw_path", default=None,
                        help="data.raw_path for YAML (default: same as --h5ad)")
    p_init.add_argument("--data-processed-dir", dest="data_processed_dir", default=None,
                        help="data.processed_dir for YAML (default: parent dir of --h5ad)")
    p_init.add_argument("--data-processed-file-name", dest="data_processed_file_name", default=None,
                        help="data.processed_file_name for YAML (default: filename of --h5ad)")
    p_init.add_argument("--u-column", dest="u_column", default="umi_rank_z",
                        help="obs column with each cell's guide UMI rank score u (default: "
                             "umi_rank_z; gpae.utils.preprocessing.add_umi_rank_z derives it). "
                             "May be absent while --clf-tau is 0: every cell is then weighted "
                             "equally in the Welch tests")
    p_init.add_argument("--guide-column", dest="guide_column", default="guide_id",
                        help="obs column with each cell's guide label (default: guide_id). "
                             "Training stops if it is missing; without per-guide labels, pass "
                             "the perturbation column")
    # "mse" is refused under --recipe legacy (checked in _resolve_init_args): it is the
    # step-matched MSE-AE baseline, whose n_iters the recipe's final model defines. Its config is
    # trained by `gpAE train --mse` (gpae/scripts/train_mse.py), not by the pipeline, which
    # dispatches nb_vae vs hurdle_crps only.
    p_init.add_argument("--use-all-as-train", dest="use_all_as_train",
                        choices=["auto", "true", "false"], default="auto",
                        help="Fold every cell into training. 'auto' (default): true under "
                             "--recipe default (init names any adata.obs['train_split'] it "
                             "overrides); under --recipe legacy, false when train_split has "
                             "cells not labelled 'train'. With false, those cells are held out "
                             "of gene weighting, AE training and the nnNU classifiers, and are "
                             "encoded at the end.")
    p_init.add_argument("--backbone", default="hurdle_crps",
                        choices=["hurdle_crps", "nb_vae", "mse"],
                        help="Representation backbone (default: hurdle_crps). "
                             "nb_vae needs raw counts in adata.layers['counts']. mse (not with "
                             "--recipe legacy): the step-matched MSE-AE baseline, trained by "
                             "`gpAE train --mse`.")
    p_init.add_argument("--clf-tau", dest="clf_tau", type=float, default=None,
                        help="Scale tau of the optional guide prior, which adds tau * u to the "
                             "nnNU classifier logits; gpAE pipeline only. Default: the recipe's, "
                             "0.0 = off in both. With --refinement on it is halved each round")
    p_init.add_argument("--no-lib-size-conditioning", dest="lib_size_conditioning",
                        action="store_false",
                        help="Disable library-size conditioning (hurdle_crps; the mse config "
                             "carries the keys but its trainer ignores them)")
    p_init.add_argument("--lib-size-column", dest="lib_size_column", default="num_rna_umi",
                        help="obs column with each cell's total UMI count, for hurdle-CRPS "
                             "library-size conditioning (default: num_rna_umi). If it is "
                             "missing, training uses ncounts, n_counts or total_counts, then the "
                             "row sums of layers['counts'], and stops if there is none")
    p_init.add_argument("--init-ae-iters", dest="init_ae_iters", type=int, default=None,
                        help="Override the derived init (the rule's steps of the initial stage)")
    p_init.add_argument("--cont-ae-iters", dest="cont_ae_iters", type=int, default=None,
                        help="Override the derived cont (the rule's steps per continuation)")
    p_init.add_argument("--unweighted-iters", dest="unweighted_iters", type=int, default=None,
                        help="Training steps of the single-run baselines (the unweighted ablation "
                             "and MSE-AE). Default: step-matched to gpAE, init + 3 x cont; under "
                             "--recipe legacy, init + 2 x cont with --budget-rule taper and the "
                             "base budget B with --budget-rule legacy")
    p_init.add_argument("--budget-scale", dest="budget_scale", type=float, default=1.0,
                        help="Scale the base training budget B = E x N / batch_size steps, "
                             "E = min(round(20000 / N x 400), 400) epochs (default 1.0). It "
                             "applies BEFORE the taper: under --budget-rule taper each "
                             "continuation is s(N) x budget_scale x B, with s(N) = 0.5 from "
                             "N = 4 x budget_taper_n up; under legacy it is budget_scale x B.")
    from gpae.hyperparams import BUDGET_RULES, BUDGET_TAPER_N, DEFAULT_BUDGET_RULE
    p_init.add_argument("--budget-rule", dest="budget_rule", choices=list(BUDGET_RULES),
                        default=None,
                        help="How the budget is split (default: taper, in both recipes). 'taper': cont = "
                             "s(N) x B with s = clip(sqrt(budget_taper_n / N), 0.5, 1) and "
                             "init = 0.375 x cont; the recipes then set the total and the "
                             "step-matched baselines. 'legacy': no taper (cont = unweighted = B, "
                             "init = 0.375 x B).")
    p_init.add_argument("--budget-taper-n", dest="budget_taper_n", type=int,
                        default=BUDGET_TAPER_N,
                        help=f"Taper rule only: N at which the taper starts (default "
                             f"{BUDGET_TAPER_N:,}; s reaches its 0.5 floor at 4x this)")
    p_init.add_argument("--batch-size", dest="batch_size", type=int, default=512,
                        help="Mini-batch size; the training budget is defined in cell-updates, so "
                             "this sets the iteration count (default 512)")
    from gpae.hyperparams import CAP_RULES, DEFAULT_CAP_FIXED
    p_init.add_argument("--cap-rule", dest="cap_rule", choices=list(CAP_RULES),
                        default=None,
                        help="How the per-pair weight cap C is chosen (probe.cap_per_category: "
                             "how many genes one pair may carry at full weight; "
                             "B_max = C x (W_max - 1)). 'fixed' (default, --recipe default): the "
                             "same cap for every dataset, set by --cap-fixed. 'legacy' (--recipe "
                             "legacy): 50, or 15 when there are > 500 perturbations per cell "
                             "type.")
    p_init.add_argument("--cap-fixed", dest="cap_fixed", type=int, default=None,
                        help=f"With --cap-rule fixed: the cap every dataset gets (an integer "
                             f">= 1; default {DEFAULT_CAP_FIXED}). Refused when the cap rule is "
                             f"legacy.")
    from gpae.hyperparams import DEFAULT_RECIPE, RECIPES, canonical_recipe
    # type= maps an alias (hyperparams.RECIPE_ALIASES) to its recipe before the choices are
    # checked, so an alias is accepted while --help lists the recipe names only.
    p_init.add_argument("--recipe", dest="recipe", type=canonical_recipe, choices=list(RECIPES),
                        default=DEFAULT_RECIPE,
                        help="The preset of settings init writes. 'default' (default): taper "
                             "budget, a fixed cap of 100, no refinement (one stage of init + "
                             "3 x cont steps), the unweighted / MSE run step-matched to that "
                             "total, at least 76 cells per pair, guide prior off. 'legacy': "
                             "taper budget, cap 50 (15 above 500 perturbations per cell type), "
                             "three refinement rounds scored at all_iter3 with the unweighted "
                             "run matched to init + 2 x cont, at least 75 cells per pair, guide "
                             "prior off. A flag given explicitly overrides the recipe; the YAML "
                             "header names it whenever a refinement setting is written (always "
                             "under 'default').")
    p_init.add_argument("--refinement", dest="refinement", choices=["on", "off"], default=None,
                        help="The optional refinement (default: the recipe's; off under "
                             "'default'). 'off': one stage of init + 3 x cont steps "
                             "(max_outer_iters 1, cont 0). 'on': an initial stage of init steps "
                             "and three refined continuations of cont steps (max_outer_iters 3); "
                             "score its final model, which `gpAE encode-final` encodes. Both "
                             "step-match the unweighted / MSE run to init + 3 x cont. "
                             "--init-ae-iters / --cont-ae-iters replace the rule's init / cont "
                             "before that total is formed.")
    p_init.set_defaults(func=cmd_init, lib_size_conditioning=True)

    # --- train ---
    p_train = subparsers.add_parser(
        "train",
        help="Train gpAE (or, with --unweighted / --mse, one of its baselines)",
    )
    p_train.add_argument("--experiment", required=True,
                         help="Experiment config name: conf/experiment/<name>.yaml under the "
                              "current directory, where `gpAE init` writes it")
    p_train.add_argument("--seed", type=int, default=None,
                         help="Random seed (default: from config)")
    p_train.add_argument("--run", type=int, default=None,
                         help="Run number (default: from config)")
    _mode = p_train.add_mutually_exclusive_group()
    _mode.add_argument("--unweighted", action="store_true",
                       help="Train the unweighted ablation instead of gpAE: one AE, "
                            "uniform gene weights, no Welch/Hill weighting and no nnNU "
                            "classifiers. Same config and overrides; works for both "
                            "backbones. Writes <paths.root_dir>/results/<task_name>/"
                            "unweighted_ae/.")
    _mode.add_argument("--mse", action="store_true",
                       help="Train the MSE-AE baseline (gpae/scripts/train_mse.py) on a config "
                            "from `gpAE init --backbone mse` (recipe default): one unweighted "
                            "autoencoder with an MSE head, train_params.n_iters steps, no "
                            "library-size conditioning (the config's lib_size_* keys are inert); "
                            "the latent is encoded from the best eval-loss checkpoint "
                            "(cache/model.pt). Writes <paths.output_dir>/run_<run>/"
                            "latent_embeddings.h5ad.")
    p_train.add_argument("--print-config", dest="print_config", action="store_true",
                         help="Print the resolved config this command would train with (Hydra's "
                              "composition, as `--cfg job --resolve` shows it) and exit without "
                              "training. Imports no torch and reads no data.")
    p_train.add_argument("overrides", nargs="*",
                         help="Additional Hydra overrides (e.g. batch_size=256)")
    p_train.set_defaults(func=cmd_train)

    # --- encode ---
    p_encode = subparsers.add_parser(
        "encode",
        help="Encode the run's cells with a trained checkpoint (optional: training already "
             "writes the latent)",
        description="Encodes the experiment's cohort with a trained checkpoint and writes two "
                    "files into the data directory (data.processed_dir): "
                    "<file>_<task_name>_sample_quantiles_latent.h5ad (the latent) and "
                    "<file>_<task_name>_sample_quantiles_orig_recon.h5ad (every cell twice, "
                    "original and reconstructed), where <file> is data.processed_file_name.",
    )
    p_encode.add_argument("--experiment", required=True,
                          help="Experiment config name")
    p_encode.add_argument("--checkpoint", default=None,
                          help="Path to a .pt checkpoint. Omit to discover it: the highest "
                               "probe_loop_<run>/stats/iter_<N> checkpoint that `gpAE train` "
                               "wrote, then the other trainers' layouts.")
    p_encode.add_argument("overrides", nargs="*",
                          help="Additional Hydra overrides")
    p_encode.set_defaults(func=cmd_encode)

    # --- encode-final ---
    p_encf = subparsers.add_parser(
        "encode-final",
        help="Encode the final model of an optional-refinement run (never encoded by the "
             "pipeline), behind a bitwise anchor",
        description="A run with max_outer_iters N >= 2 encodes the start of each outer iteration "
                    "(all_iterN = iter_{N-1}/finetuned_model.pt) and never its final model, "
                    "iter_N/finetuned_model.pt. This encodes it with the pipeline's own cohort and "
                    "encoder, after checking that re-encoding iter_{N-1}/finetuned_model.pt "
                    "reproduces the stored all_iterN latent (default: bitwise; exit 3 and no "
                    "final latent otherwise). Writes <stem>__final_model.h5ad, "
                    "<stem>__after_cont{N-1}_reencode.h5ad and <stem>__final_model_encode_anchor.json "
                    "next to the stored latent, and refuses to overwrite.",
    )
    p_encf.add_argument("--experiment", required=True,
                        help="Experiment config name the run was trained with")
    p_encf.add_argument("--stats-dir", dest="stats_dir", default=None,
                        help="The run's probe_loop_<run>/stats directory. Default: where "
                             "`gpAE train --experiment <name>` with the same overrides wrote it")
    p_encf.add_argument("--run", type=int, default=None,
                        help="Run number (probe_loop_<run>; default: from config)")
    p_encf.add_argument("--iteration", type=int, default=None,
                        help="The outer iteration N whose final model to encode (default: the "
                             "last iter_N with a finetuned_model.pt; must be >= 2)")
    p_encf.add_argument("--out", default=None, help="Output h5ad of the final-model latent")
    p_encf.add_argument("--anchor-out", dest="anchor_out", default=None,
                        help="Output h5ad of the anchor re-encode")
    p_encf.add_argument("--anchor-tol", dest="anchor_tol", type=float, default=None,
                        help="Largest |dZ| the anchor accepts (default 0.0: bitwise)")
    p_encf.add_argument("--allow-cpu", dest="allow_cpu", action="store_true",
                        help="Run without a GPU. A GPU-encoded latent cannot be reproduced "
                             "bitwise on a CPU, so use this only for a run encoded on a CPU")
    p_encf.add_argument("overrides", nargs="*",
                        help="Additional Hydra overrides (reconstruct_gex.yaml + the experiment)")
    p_encf.set_defaults(func=cmd_encode_final)

    # --- decode ---
    p_decode = subparsers.add_parser(
        "decode",
        help="Decode a latent (possibly edited) back to gene expression",
    )
    p_decode.add_argument("--latent", required=True,
                          help="latent h5ad, as written by `gpAE train`/`gpAE encode` -- "
                               "or your own edit of one, same dimension and column order")
    p_decode.add_argument("--config", required=True, help="the run's experiment YAML")
    p_decode.add_argument("--checkpoint", required=True, help=".pt from `gpAE train`")
    p_decode.add_argument("--out", required=True, help="output h5ad of gene expression")
    p_decode.add_argument("--reference", default=None,
                          help="h5ad to take var_names from (default: the config's data)")
    p_decode.add_argument("--n-genes", dest="n_genes", type=int, default=None,
                          help="genes the model was trained on (default: the number of genes "
                               "in --reference, or in the config's data file)")
    p_decode.add_argument("--library", default="mean",
                          help="'mean' (default), a number, or an obs column with "
                               "per-cell totals (e.g. total_umi)")
    p_decode.add_argument("--recon-strategy", dest="recon_strategy", default="median",
                          choices=["median", "mean", "sample"])
    p_decode.add_argument("--zero-gate", dest="zero_gate", default="expected",
                          choices=["expected", "sample"],
                          help="'expected' (default) is deterministic; 'sample' draws the "
                               "zero gate as training does")
    p_decode.set_defaults(func=cmd_decode)

    # --- reconstruct ---
    p_recon = subparsers.add_parser(
        "reconstruct",
        help="Reconstruct gene expression from a trained checkpoint",
    )
    p_recon.add_argument("--experiment", required=True,
                         help="Experiment config name (from `gpAE init`)")
    p_recon.add_argument("--run", type=int, default=None,
                         help="Run number: read probe_loop_<run>, where `gpAE train --run N` wrote it "
                              "(default: from config)")
    p_recon.add_argument("--checkpoint", default=None,
                         help="Explicit checkpoint path (standalone mode). Omit to walk the "
                              "pipeline's iter_N stages, found where `gpAE train` with the same "
                              "experiment and overrides wrote them.")
    p_recon.add_argument("--stage-name", default=None,
                         help="Label for the reconstruction when --checkpoint is given "
                              "(e.g. unweighted)")
    p_recon.add_argument("--recon-strategy", default=None,
                         choices=["median", "mean", "sample"],
                         help="How to collapse the decoded distribution. Use `sample` for "
                              "reconstruction-fidelity benchmarks: distributional metrics such "
                              "as W1 compare one predictive SAMPLE per cell with the data.")
    p_recon.add_argument("--sample-latent", dest="sample_latent", action="store_true",
                         help="NB-VAE only: decode from z ~ q(z|x) instead of the posterior "
                              "mean. With --recon-strategy sample this matches scVI's "
                              "posterior_predictive_sample. Ignored for hurdle-CRPS/MSE, whose "
                              "encoder is deterministic.")
    p_recon.add_argument("overrides", nargs="*",
                         help="Additional Hydra overrides")
    p_recon.set_defaults(func=cmd_reconstruct)

    # --- info ---
    p_info = subparsers.add_parser(
        "info",
        help="Print environment and version information",
    )
    p_info.set_defaults(func=cmd_info)

    # Parse and dispatch
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(0)
    if args.command == "init":
        _resolve_init_args(p_init, args)

    args.func(args)


if __name__ == "__main__":
    main()
