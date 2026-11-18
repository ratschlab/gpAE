"""
Config generation utilities for gpAE.

Generates Hydra experiment and pipeline YAML configs from auto-derived
hyperparameters.
"""

from pathlib import Path
from typing import Dict, List


VALID_BACKBONES = ("hurdle_crps", "nb_vae", "mse")


def write_experiment_yaml(
    params: Dict,
    experiment_name: str,
    data_raw_path: str,
    data_processed_dir: str,
    data_processed_file_name: str,
    u_column: str,
    guide_column: str,
    perturbation_column: str,
    cell_types: List[str],
    cell_type_column: str,
    control_condition: str,
    output_path: str,
    backbone: str = "hurdle_crps",
    clf_tau: float = 0.0,
    lib_size_conditioning: bool = True,
    lib_size_column: str = "num_rna_umi",
    init_ae_iters: int = None,
    cont_ae_iters: int = None,
    unweighted_iters: int = None,
    use_all_as_train: bool = True,
) -> None:
    """Write a complete experiment YAML config with auto-derived parameters.

    ``backbone`` selects the representation model and thereby the shape of the
    ``model`` / ``train_params`` blocks:
      - ``hurdle_crps`` : quantile-CRPS autoencoder (default).
      - ``nb_vae``      : scVI-style NB-VAE (auto-derived ``beta_kl`` /
                          ``kl_warmup_iters``; the h5ad must carry a counts layer).
      - ``mse``         : plain MSE autoencoder baseline, trained by
                          ``gpAE train --mse`` (gpae/scripts/train_mse.py; always
                          unweighted, no library-size conditioning -- the
                          ``lib_size_*`` keys written below are inert for it).

    For ``hurdle_crps`` and ``nb_vae`` the config also carries an ``unweighted``
    block, so the *same* file drives both the gpAE pipeline
    (``train_gpae.py``) and the unweighted ablation
    (``train_unweighted.py``). ``clf_tau`` is the scale of the optional guide
    prior on the nnNU classifier logits (gpAE pipeline only; 0.0 = off).
    """
    if backbone not in VALID_BACKBONES:
        raise ValueError(f"backbone must be one of {VALID_BACKBONES}, got {backbone!r}")

    # Training lengths: derived from the budget rule unless explicitly overridden.
    # The single-run length (unweighted block / MSE n_iters) is init + 2*cont under the
    # "taper" budget rule (step-matched to the scored latent, computed from the EFFECTIVE
    # init/cont so init_ae_iters / cont_ae_iters overrides carry through) and the derived
    # unweighted_iters (the base budget B) under "legacy"; it falls back to cont_ae_iters for
    # a params dict without `unweighted_iters`.
    # Recipe / --refinement path (params from derive_all(..., refinement=True/False); what `gpAE init`
    # writes by default, recipe default: refinement off): the init/cont
    # overrides replace the RULE's (refinement-arm) values first; the final model is
    # init + 3*cont of those; without refinement that total becomes one stage (cont 0). The single
    # run (unweighted block / MSE n_iters) is step-matched to the final model unless given.
    recipe_path = params.get("refinement") is not None
    # Refinement unset (--recipe legacy, or derive_all's default): the legacy layout, the
    # 3-outer-iteration loop scored at all_iter3. The recipe path below sets its own.
    max_outer = 3
    if recipe_path:
        from gpae.hyperparams import REFINEMENT_OUTER_ITERS as R, recipe_header
        base_init = init_ae_iters if init_ae_iters is not None else params["rule_init_ae_iters"]
        base_cont = cont_ae_iters if cont_ae_iters is not None else params["rule_cont_ae_iters"]
        final = base_init + R * base_cont
        if params["refinement"]:
            init_iters, cont_iters = base_init, base_cont
        else:
            init_iters, cont_iters = final, 0
        max_outer = params["max_outer_iters"]
        step_matched = unweighted_iters is None
        unw_iters = unweighted_iters if unweighted_iters is not None else final
        step_note = (f"# step-matched to the final model "
                     f"(init + {R}*cont = {base_init} + {R}*{base_cont} = {final})")
        l3_note = (None if params["refinement"] else
                   f"# no refinement: one u-weighted stage of init + {R}*cont = {base_init} + {R}*{base_cont}"
                   f" steps (the refinement arm's final model), cont 0")
    else:
        init_iters = init_ae_iters if init_ae_iters is not None else params["init_ae_iters"]
        cont_iters = cont_ae_iters if cont_ae_iters is not None else params["cont_ae_iters"]
        step_matched = unweighted_iters is None and bool(params.get("unweighted_step_matched"))
        if unweighted_iters is not None:
            unw_iters = unweighted_iters
        elif step_matched:
            unw_iters = init_iters + 2 * cont_iters
        else:
            unw_iters = params.get("unweighted_iters", cont_iters)
        step_note = (f"# step-matched to the scored latent all_iter3 "
                     f"(init + 2*cont = {init_iters} + 2*{cont_iters})")
        l3_note = None
    # Library-size conditioning applies to the count-agnostic AEs (hurdle/MSE); the
    # NB-VAE factors out depth via the observed library, so it takes no such key.
    use_libcond = lib_size_conditioning and backbone in ("hurdle_crps", "mse")

    lines = []
    lines.append("# @package _global_")
    lines.append(f"# Auto-derived hyperparameters from gpAE init (backbone={backbone})")
    if recipe_path:
        lines.extend(recipe_header(params, init_ae_iters, cont_ae_iters, unweighted_iters))
    lines.append(f'experiment_name: "{experiment_name}"')
    lines.append("")
    lines.append("data:")
    lines.append(f"  raw_path: {data_raw_path}")
    lines.append(f"  processed_dir: {data_processed_dir}")
    lines.append(f'  processed_file_name: "{data_processed_file_name}"')
    lines.append(f"  u_column: '{u_column}'")
    lines.append(f"  guide_column: '{guide_column}'")
    lines.append(f"  perturbation_column: '{perturbation_column}'")
    if backbone == "nb_vae":
        lines.append("  # NB-VAE trains on raw counts: the h5ad must carry an integer")
        lines.append("  # .layers['counts'] (referenced by model.counts_layer below).")
    lines.append("")
    lines.append(f'task_name: "{experiment_name}"')
    lines.append("")
    if use_all_as_train:
        lines.append("use_all_as_train: true")
    else:
        lines.append("# The h5ad carries a train_split with held-out cells, so they are")
        lines.append("# kept out of gene weighting, AE training and the probe. Set this to")
        lines.append("# true to fold them back into training.")
        lines.append("use_all_as_train: false")
    lines.append("")
    lines.append("logger:")
    lines.append("  wandb_config:")
    lines.append(f'    name: "{experiment_name}"')
    lines.append(f'    job_type: "{experiment_name}"')
    lines.append("")
    lines.append("cell_types_of_interest:")
    for ct in cell_types:
        lines.append(f"  - '{ct}'")
    lines.append("")
    lines.append(f'cell_type_column: "{cell_type_column}"')
    lines.append(f'control_condition: "{control_condition}"')
    lines.append("")

    # --- model block (backbone-specific) ---
    lines.append("model:")
    if backbone == "nb_vae":
        lines.append("  backbone: nb_vae")
        lines.append("  latent_dim: 50")
        lines.append("  hidden_units: [512, 512]")
        lines.append("  n_layers: 2")
        lines.append('  likelihood: "nb"          # NB default; "zinb" toggles zero-inflation')
        lines.append('  dispersion: "gene"')
        lines.append("  dropout: 0.1")
        lines.append('  counts_layer: "counts"')
        lines.append("  # KL weight min(1, 20000 / N_cells), floored at 0.02:")
        lines.append(f"  beta_kl: {params['beta_kl']}")
        lines.append(f"  kl_warmup_iters: {params['kl_warmup_iters']}")
    elif backbone == "mse":
        lines.append("  latent_dim: 50")
        lines.append("  hidden_units: [512, 512]")
        lines.append("  beta: 0.01")
        lines.append("  dropout: 0.0")
    else:  # hurdle_crps
        lines.append("  backbone: hurdle_crps")
        lines.append("  latent_dim: 50")
        lines.append("  hidden_units: [512, 512]")
        lines.append("  beta: 0.01")
        lines.append("  dropout: 0.0")
    if use_libcond:
        lines.append("  lib_size_conditioning: true")
        lines.append(f'  lib_size_column: "{lib_size_column}"')
    lines.append("")

    # NB-VAE uses scvi-tools' default Adam lr (1e-3); other backbones inherit adam_AE (1e-4).
    if backbone == "nb_vae":
        lines.append("optimizer:")
        lines.append("  lr: 1e-3")
        lines.append("")

    # --- probe block (shared; clf_input_scale only for the unit-scale NB-VAE latent) ---
    lines.append("probe:")
    lines.append("  init_pi: 0.9")
    lines.append("  clf_iters: 7000")
    lines.append("  weight_decay: 5e-4")
    lines.append("  lr: 1e-4")
    lines.append("  hidden: [16]")
    lines.append("  dropout: 0.5")
    lines.append("  ctrl_mean_r_threshold: 0.15")
    lines.append('  ctrl_weight_mode: "r_matched"')
    lines.append(f"  max_outer_iters: {max_outer}")
    lines.append("  welch_gamma: 1.0")
    lines.append(f'  variance_moderation: "{params["variance_moderation"]}"')
    if params["se_moderation_quantile"] is not None:
        lines.append(f"  se_moderation_quantile: {params['se_moderation_quantile']}")
    lines.append("  mask_weight: 1000")
    lines.append(f"  clf_tau: {clf_tau}")
    # Record the cap rule next to the cap, under "fixed" only. A legacy-rule config has no such
    # line.
    if params.get("cap_rule") == "fixed":
        lines.append(f"  # cap rule: fixed ({params['cap_per_category']})")
    lines.append(f"  cap_per_category: {params['cap_per_category']}")
    lines.append(f"  bonferroni_alpha_r: {params['bonferroni_alpha']}")
    lines.append(f"  bonferroni_alpha_u: {params['bonferroni_alpha']}")
    lines.append("  oof_k_folds: 3")
    lines.append(f"  hill_n: {params['hill_n']}")
    lines.append("  hill_B_max: null")
    lines.append(f"  min_cells_per_ctpert: {params['min_cells_per_ctpert']}")
    if backbone == "nb_vae":
        lines.append("  # NB-VAE latent is ~unit scale -> rescale the probe input to target_std:")
        lines.append("  clf_input_scale:")
        lines.append("    enabled: true")
        lines.append("    target_std: 0.03")
    lines.append("")

    # must match the batch the budget was derived with (the budget is defined in cell-updates)
    lines.append(f"batch_size: {params.get('batch_size', 512)}")
    lines.append("")

    # --- train_params block (backbone-specific) ---
    lines.append("train_params:")
    # Record the budget rule and its inputs, under "taper" only. A legacy-rule config has no
    # such lines.
    if params.get("budget_rule") == "taper":
        lines.append(f"  # budget rule 'taper' at N = {params['budget_n_cells']:,}: "
                     f"s = clip(sqrt({params['budget_taper_n']:,} / N), 0.5, 1) = "
                     f"{params['budget_taper_s']:.4f}, budget_scale {params.get('budget_scale', 1.0):g}")
        if init_ae_iters is None and cont_ae_iters is None:
            lines.append("  # (cont = s x budget_scale x B, init = 0.375 x cont, each rounded to 1,000;")
            lines.append("  #  B = E x N / batch_size, E = min(round(20000 / N x 400), 400) epochs)")
        else:
            lines.append("  # (init/cont were set explicitly, overriding the values this rule derives)")
    if backbone == "mse":
        if step_matched:
            lines.append(f"  {step_note}")
        lines.append(f"  n_iters: {unw_iters}")
    else:
        # quantile grid: depth 5 -> 1/32 spacing + borders (33 quantiles). Real for
        # hurdle-CRPS; for NB-VAE it is unused by the model but still REQUIRED by the
        # shared resolve_quantiles() call (else Hydra: "quantiles not in struct").
        # (MSE intentionally omits it: reconstruct.py detects MSE by its absence.)
        lines.append("  quantile_depth: 5")
        lines.append("  reconstruction: 'sample'")
        if l3_note:
            lines.append(f"  {l3_note}")
        lines.append(f"  init_ae_iters: {init_iters}")
        lines.append(f"  cont_ae_iters: {cont_iters}")
    lines.append(f"  eval_freq: {params['eval_freq']}")
    lines.append(f"  logs_freq: {params['logs_freq']}")
    lines.append(f"  cache_freq: {params['cache_freq']}")
    lines.append(f"  logs_freq_heavy: {params['logs_freq_heavy']}")
    lines.append("")

    # --- unweighted single-AE baseline (CRPS / NB-VAE share the config) ---
    if backbone in ("hurdle_crps", "nb_vae"):
        lines.append("# Unweighted single-AE baseline: run this same config with")
        lines.append(f"#   gpAE train --unweighted --experiment {experiment_name}")
        lines.append("unweighted:")
        if step_matched:
            lines.append(f"  {step_note}")
        lines.append(f"  n_iters: {unw_iters}")
        lines.append("  reconstruct: false")
        lines.append("")

    lines.append("perturbations_of_interest: null")
    lines.append("")
    lines.append("features: 'all'")
    lines.append("")
    lines.append("weighted_features: null")
    lines.append("")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote experiment config to {output_path} (backbone={backbone})")

