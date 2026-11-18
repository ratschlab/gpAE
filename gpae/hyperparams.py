"""
Auto-derive pipeline hyperparameters from dataset properties.

Core derivation logic behind the CLI's `gpAE init` (gpae/cli.py).

Derivation rules:
  - bonferroni_alpha = min(0.05, 1 / N_pert_per_CT)  -- pair-level Bonferroni; N_pert_per_CT is
    the mean number of tested perturbations per cell type, truncated (compute_dataset_stats)
  - hill_n = round(4 + log10(N_pairs))               -- sigmoid steepness
  - cap_per_category: cap_rule "fixed" (the default) = one cap for every dataset
    (cap_fixed, default 100); cap_rule "legacy" = 50, or 15 when > 500 perts/CT; see
    derive_cap_per_category()
  - variance_moderation: "none" if median_cells >= 200, else "s0" (q=0.05)
  - AE iters: a budget of B = E x N / batch_size steps with E = min(round(20000/N x 400), 400)
    epochs, tapered for large N (budget_rule "taper", the default) or not (budget_rule
    "legacy"); see derive_training_budget()
  - refinement (set by the recipe, or `--refinement`): without refinement one u-weighted
    stage of init + 3*cont steps (max_outer_iters 1, cont 0); with it the 3-outer-iteration
    loop. Either way the unweighted / MSE single run is step-matched to the final model
    (init + 3*cont); see derive_all() and RECIPES

`gpAE init` applies a recipe: "default" unless told otherwise, or "legacy"; see RECIPES.
"""

import math
import numbers
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Dataset statistics
# ---------------------------------------------------------------------------

DEFAULT_MIN_CELLS = 76       # min cells per (cell type, perturbation) pair (--recipe legacy: 75)


def compute_dataset_stats(
    h5ad_path: str,
    ct_col: str,
    pert_col: str,
    ctrl: str,
    cell_types: List[str],
    min_cells: int = DEFAULT_MIN_CELLS,
) -> Dict:
    """Load an h5ad and compute dataset characteristics for hyperparameter derivation."""
    import anndata as ad
    import numpy as np

    # Only read obs (cell metadata) and var (gene names) — skip the expression matrix
    adata = ad.read_h5ad(h5ad_path, backed='r')

    # Filter to requested cell types
    mask_ct = adata.obs[ct_col].isin(cell_types)
    obs = adata.obs[mask_ct].copy()
    N_genes = adata.n_vars
    adata.file.close()

    N_cells = len(obs)
    N_CT = len(cell_types)

    # Per-CT perturbation counts (excluding control, excluding pairs with < min_cells)
    pert_counts_per_ct = []
    cells_per_pert_ct = []
    for ct in cell_types:
        ct_data = obs[obs[ct_col] == ct]
        perts = ct_data[pert_col].unique()
        perts = [p for p in perts if p != ctrl]
        n_valid = 0
        for p in perts:
            n_cells_pair = (ct_data[pert_col] == p).sum()
            if n_cells_pair >= min_cells:
                n_valid += 1
                cells_per_pert_ct.append(int(n_cells_pair))
        pert_counts_per_ct.append(n_valid)

    N_pert_per_CT = int(np.mean(pert_counts_per_ct)) if pert_counts_per_ct else 1
    N_pairs = sum(pert_counts_per_ct)
    median_cells_per_pert = int(np.median(cells_per_pert_ct)) if cells_per_pert_ct else 0

    # Control cell count
    n_ctrl = int((obs[pert_col] == ctrl).sum())

    return {
        "N_cells": N_cells,
        "N_genes": N_genes,
        "N_CT": N_CT,
        "N_pert_per_CT": N_pert_per_CT,
        "N_pairs": N_pairs,
        "median_cells_per_pert": median_cells_per_pert,
        "n_ctrl": n_ctrl,
        "pert_counts_per_ct": pert_counts_per_ct,
        "cells_per_pert_ct": cells_per_pert_ct,
        "min_cells": min_cells,
    }


# ---------------------------------------------------------------------------
# Derivation rules
# ---------------------------------------------------------------------------

def derive_bonferroni_alpha(N_pert_per_CT: int) -> float:
    """
    Pair-level Bonferroni correction for the Hill midpoint threshold.

    alpha = min(0.05, 1 / N_pert_per_CT), clamped to [1e-6, 0.05].

    The Hill midpoint K_p = -log10(alpha / G). Standard Bonferroni (alpha=0.05)
    corrects for G genes. But we test N_pert_per_CT pairs per cell type, and most
    may be FP. Setting alpha = 1/N_pert_per_CT gives E[spurious upweighted genes
    across all FP pairs] <= 1.
    """
    alpha = min(0.05, 1.0 / max(N_pert_per_CT, 1))
    alpha = max(1e-6, min(0.05, alpha))
    return alpha


def derive_hill_n(N_pairs: int) -> float:
    """
    Hill coefficient (sigmoid steepness around K_p).

    hill_n = round(4 + log10(N_pairs)), clamped to [4, 12].

    Each order of magnitude increase in tested pairs adds +1 to the Hill coefficient,
    tightening the transition zone around K_p to reduce FP gene upweighting leakage.
    The constant 4 is the minimum for a well-shaped sigmoid (~0.7 log-unit transition).
    """
    n = round(4.0 + math.log10(max(N_pairs, 1)))
    n = max(4.0, min(12.0, n))
    return float(n)


CAP_RULES = ("legacy", "fixed")
DEFAULT_CAP_RULE = "fixed"   # "legacy" gives 50, or 15 above 500 perturbations per cell type
DEFAULT_CAP_FIXED = 100    # fixed rule: the cap every dataset gets unless told otherwise


def derive_cap_per_category(N_pert_per_CT: int, rule: str = DEFAULT_CAP_RULE,
                            fixed: int = DEFAULT_CAP_FIXED) -> int:
    """
    Per-pair weight budget cap: how many genes one (cell type, perturbation) pair may
    carry at the full W_max weight before its weights are rescaled.

    B_max = cap_per_category * (W_max - 1).

    ``rule="fixed"`` (default) -- ``fixed`` for every dataset, whatever N_pert_per_CT
    (default 100). ``fixed`` must be an integer >= 1.

    ``rule="legacy"`` -- 50, lowered to 15 for datasets with many perturbations (> 500 per
    CT) to keep FP pairs from accumulating too much total weight. ``fixed`` is ignored.

    Raises ValueError for an unknown ``rule`` and, under "fixed", for an invalid ``fixed``.
    """
    if rule not in CAP_RULES:
        raise ValueError(f"cap_rule must be one of {CAP_RULES}, got {rule!r}")
    if rule == "fixed":
        if isinstance(fixed, bool) or not isinstance(fixed, numbers.Integral) or fixed < 1:
            raise ValueError(f"cap_fixed must be an integer >= 1, got {fixed!r}")
        return int(fixed)
    if N_pert_per_CT > 500:
        return 15
    return 50


def derive_variance_moderation(median_cells_per_pert: int) -> Tuple[str, Optional[float]]:
    """
    Whether to use SAM-style variance moderation in Welch's t-test.

    With few cells per perturbation group (<200), per-gene variance estimates
    are noisy (CV ~ 1/sqrt(2*df)). SAM-style s0 stabilization (q=0.05)
    adds a conservative floor to the standard error.
    """
    if median_cells_per_pert >= 200:
        return "none", None
    else:
        return "s0", 0.05


DEFAULT_BATCH_SIZE = 512
INIT_FRAC = 0.375          # init_ae_iters as a fraction of cont_ae_iters
BUDGET_ROUND_TO = 1000     # round the derived budget to this granularity
BUDGET_RULES = ("taper", "legacy")
DEFAULT_BUDGET_RULE = "taper"
BUDGET_TAPER_N = 187_500   # taper rule: N above which the per-continuation budget shrinks
BUDGET_TAPER_MIN = 0.5     # taper rule: the floor of the taper factor s


def scvi_equivalent_iters(N_cells: int, batch_size: int = DEFAULT_BATCH_SIZE,
                          scale: float = 1.0, round_to: int = BUDGET_ROUND_TO) -> int:
    """The base training budget B, expressed in ITERATIONS (mini-batch steps).

    B = E * N / batch_size with E = min(round(20000/N * 400), 400) epochs (the default
    max_epochs heuristic of scvi-tools). E * N is the budget in *cell-updates*. For
    N >= 20,000 the N cancels, so it is a CONSTANT ~8.0e6 cell-updates at any dataset size,
    while E falls from 205 epochs at 39k cells to 10 at 800k. The budget is defined in
    cell-updates and converted to iterations via the batch size.

    Returns ``scale * B``, rounded to ``round_to`` and at least ``round_to``.
    """
    epochs = min(round((20000.0 / max(N_cells, 1)) * 400.0), 400)
    iters = scale * epochs * N_cells / float(batch_size)
    return max(round_to, int(round(iters / round_to) * round_to))


def suggest_ae_iters(N_cells: int, batch_size: int = DEFAULT_BATCH_SIZE,
                     budget_scale: float = 1.0) -> Tuple[int, int, int]:
    """AE training budget without a taper. Returns (init, cont, unweighted).

    With ``B = scvi_equivalent_iters(...)``, the base budget in iterations:
      unweighted = B          -> the single-AE baseline runs one budget B
      cont       = B          -> one budget B per outer continuation
      init       = 0.375 * B  -> warm start
    so the benchmarked latent (``init + 2*cont``) costs 2.375*B.

    This is ``budget_rule="legacy"``. ``derive_all`` / ``gpAE init`` default to the
    ``"taper"`` rule (:func:`derive_training_budget`).
    """
    B = scvi_equivalent_iters(N_cells, batch_size, budget_scale)
    init = max(BUDGET_ROUND_TO, int(round(INIT_FRAC * B / BUDGET_ROUND_TO) * BUDGET_ROUND_TO))
    return init, B, B


def budget_taper_factor(N_cells: int, budget_taper_n: int = BUDGET_TAPER_N) -> float:
    """Taper factor s(N) = clip(sqrt(budget_taper_n / N), 0.5, 1).

    1 for N <= budget_taper_n (small/medium data keep the full budget B per continuation),
    falling as 1/sqrt(N) above it and floored at 0.5, which is reached at
    N = 4 * budget_taper_n (750,000 for the default).
    """
    return float(min(1.0, max(BUDGET_TAPER_MIN,
                              math.sqrt(budget_taper_n / float(max(N_cells, 1))))))


def derive_training_budget(N_cells: int, batch_size: int = DEFAULT_BATCH_SIZE,
                           budget_scale: float = 1.0,
                           budget_rule: str = DEFAULT_BUDGET_RULE,
                           budget_taper_n: int = BUDGET_TAPER_N,
                           unweighted_step_matched: Optional[bool] = None) -> Dict:
    """AE training budget + NB-VAE KL warm-up under the chosen ``budget_rule``.

    Let ``B`` be the base budget (:func:`scvi_equivalent_iters`, rounded to 1,000).

    ``"legacy"`` -- no taper (:func:`suggest_ae_iters`): ``cont = B``, ``init = 0.375*B``,
    unweighted ``= B``; ``budget_scale`` multiplies the raw budget before it is rounded to
    ``B``.

    ``"taper"`` (default) --
      s          = clip(sqrt(budget_taper_n / N), 0.5, 1)         (:func:`budget_taper_factor`)
      B_scaled   = round_1000(budget_scale * raw budget)          (= the legacy cont)
      cont       = round_1000(s * B_scaled),        floor 1,000
      init       = round_1000(0.375 * cont),        floor 1,000
      unweighted = init + 2*cont   -> step-matched to the latent the three-round layout
                                      scores (all_iter3); the recipes replace it
    Order: ``budget_scale`` enters exactly as in legacy (it scales the raw budget, which is
    then rounded), and the taper multiplies that rounded budget. Both factors are
    multiplicative, so ``cont ~ budget_scale * s * B`` either way; only the rounding point
    differs, and this one (i) gives exactly ``cont = round_1000(s*B)`` at the default
    ``budget_scale=1`` and (ii) makes taper init/cont identical to legacy wherever s = 1
    (N <= budget_taper_n) at EVERY ``budget_scale`` -- there only the unweighted length
    differs.

    In BOTH rules ``kl_warmup_iters`` is derived from the UN-tapered init (the init the
    legacy rule gives at the same ``batch_size``/``budget_scale``), so the NB-VAE warm-up
    does not shrink with the taper.

    ``unweighted_step_matched``: None -> the rule's default (taper: True, legacy: False);
    True -> unweighted = init + 2*cont; False -> unweighted = cont (one continuation).

    Returns the three iteration counts, ``kl_warmup_iters``, and the rule's inputs
    (``budget_rule``, ``budget_n_cells``, ``budget_taper_n``, ``budget_taper_s`` -- the
    factor actually applied, 1.0 under legacy -- and ``unweighted_step_matched``).
    """
    if budget_rule not in BUDGET_RULES:
        raise ValueError(f"budget_rule must be one of {BUDGET_RULES}, got {budget_rule!r}")
    legacy_init, legacy_cont, _ = suggest_ae_iters(N_cells, batch_size, budget_scale)
    if budget_rule == "legacy":
        s, init, cont = 1.0, legacy_init, legacy_cont
        step_matched = False if unweighted_step_matched is None else bool(unweighted_step_matched)
    else:
        s = budget_taper_factor(N_cells, budget_taper_n)
        # legacy_cont is the scaled, rounded base budget (see "Order" above)
        cont = max(BUDGET_ROUND_TO,
                   int(round(s * legacy_cont / BUDGET_ROUND_TO) * BUDGET_ROUND_TO))
        init = max(BUDGET_ROUND_TO,
                   int(round(INIT_FRAC * cont / BUDGET_ROUND_TO) * BUDGET_ROUND_TO))
        step_matched = True if unweighted_step_matched is None else bool(unweighted_step_matched)
    return {
        "init_ae_iters": init,
        "cont_ae_iters": cont,
        "unweighted_iters": init + 2 * cont if step_matched else cont,
        "kl_warmup_iters": derive_kl_warmup_iters(legacy_init),
        "budget_rule": budget_rule,
        "budget_n_cells": int(N_cells),
        "budget_taper_n": int(budget_taper_n),
        "budget_taper_s": s,
        "unweighted_step_matched": step_matched,
    }


def derive_beta_kl(N_cells: int) -> float:
    """
    KL weight (beta) for the NB-VAE backbone: min(1, 20000 / N), floored at 0.02.

    Datasets of up to 20,000 cells get the standard ELBO weight of 1.0. Above that the
    weight falls as 1/N (0.2 at 100,000 cells), and the 0.02 floor keeps a minimal
    identifiability prior on very large datasets. Rounded to 4 decimals.
    """
    beta = 20000.0 / max(N_cells, 1)
    return round(float(max(0.02, min(1.0, beta))), 4)


def derive_kl_warmup_iters(init_ae_iters: int) -> int:
    """
    Linear KL-warmup length for the NB-VAE backbone.

    ~30% of the initial AE stage (rounded to nearest 100): long enough for latent
    factors to establish before beta reaches its target (avoiding posterior collapse
    at the cold start), short enough that most of training runs at the target KL.
    """
    return int(max(100, round(0.3 * init_ae_iters / 100) * 100))


# ---------------------------------------------------------------------------
# Recipes: the named presets `gpAE init` applies ("default" unless told otherwise)
# ---------------------------------------------------------------------------

REFINEMENT_OUTER_ITERS = 3   # the optional refinement: initial stage + 3 refined continuations (final model)

# The settings a recipe fixes: each takes the recipe's value; an explicitly given flag always wins.
RECIPE_KEYS = ("budget_rule", "cap_rule", "cap_fixed", "refinement", "min_cells", "clf_tau")
DEFAULT_RECIPE = "default"   # what `gpAE init` applies without --recipe
RECIPES = {
    # The default recipe: taper budget, one fixed cap of 100 for every dataset, NO refinement (one
    # u-weighted stage of init + 3*cont steps = the length of the optional refinement's final model),
    # the unweighted / MSE baselines step-matched to that total, min 76 cells per (cell type,
    # perturbation) pair, no guide prior (clf_tau 0), Gini boosts on (the code default: nothing is
    # written). `--refinement on` gives the optional refinement of the same recipe.
    "default": {"budget_rule": "taper", "cap_rule": "fixed", "cap_fixed": 100, "refinement": False,
                "min_cells": 76, "clf_tau": 0.0},
    # The legacy recipe: taper budget, the legacy cap (50, or 15 above 500 perturbations per cell
    # type), refinement unset (the 3-outer-iteration layout scored at all_iter3, the unweighted run
    # matched to init + 2*cont), min 75 cells, clf_tau 0. Add `--budget-rule legacy` for the
    # budget without a taper.
    "legacy": {"budget_rule": "taper", "cap_rule": "legacy", "cap_fixed": 100, "refinement": None,
               "min_cells": 75, "clf_tau": 0.0},
}
# Other names for a recipe. --recipe and resolve_recipe accept them; --help does not list them.
RECIPE_ALIASES = {"paper": "default"}
RECIPE_FLAGS = {"budget_rule": "--budget-rule", "cap_rule": "--cap-rule", "cap_fixed": "--cap-fixed",
                "refinement": "--refinement", "min_cells": "--min-cells", "clf_tau": "--clf-tau"}


def canonical_recipe(name: Optional[str]) -> Optional[str]:
    """Map an alias in RECIPE_ALIASES to the recipe it names; return any other name unchanged."""
    return RECIPE_ALIASES.get(name, name)


def _flag_value(key, v):
    if key == "refinement":
        return {True: "on", False: "off", None: "unset"}[v]
    return str(v)


def resolve_recipe(recipe: Optional[str], explicit: Optional[Dict] = None,
                   flags: Optional[Dict[str, str]] = None) -> Tuple[Dict, List[str]]:
    """Settings for `gpAE init`: the recipe's values (``recipe`` None = DEFAULT_RECIPE, "default"),
    every explicitly given setting winning. An alias (RECIPE_ALIASES) selects the recipe it names.

    ``explicit`` maps RECIPE_KEYS to the values the user gave (absent / None = not given;
    ``refinement`` as a bool). Returns ``(settings, overrides)``: ``settings`` has every RECIPE_KEY;
    ``overrides`` lists, for the YAML header, each explicit setting that the recipe would otherwise have
    set, as '<flag> <value> (recipe <name>: <recipe value>)'. The header is written only when the
    resolved refinement is set, so the "legacy" recipe's configs carry none.

    Raises ValueError for an unknown recipe, for ``cap_fixed`` given while the resolved cap rule is not
    "fixed" (the legacy rule would ignore it) and for a ``cap_fixed`` that is not an integer >= 1.
    """
    flags = flags or RECIPE_FLAGS
    explicit = {k: v for k, v in (explicit or {}).items() if v is not None}
    unknown = set(explicit) - set(RECIPE_KEYS)
    if unknown:
        raise ValueError(f"not recipe settings: {sorted(unknown)}")
    recipe = DEFAULT_RECIPE if recipe is None else canonical_recipe(recipe)
    if recipe not in RECIPES:
        raise ValueError(f"recipe must be one of {tuple(RECIPES)}, got {recipe!r}")
    settings = {**RECIPES[recipe], **explicit}
    if "cap_fixed" in explicit and settings["cap_rule"] != "fixed":
        raise ValueError(f"{flags['cap_fixed']} requires {flags['cap_rule']} fixed ({flags['cap_rule']} "
                         f"{settings['cap_rule']} derives the cap from the data and would ignore it)")
    cf = settings["cap_fixed"]
    if isinstance(cf, bool) or not isinstance(cf, numbers.Integral) or cf < 1:
        raise ValueError(f"{flags['cap_fixed']} must be an integer >= 1, got {cf!r}")
    overrides = []
    for k in RECIPE_KEYS:
        if k in explicit:
            if k == "cap_fixed" and settings["cap_rule"] != "fixed":
                continue
            overrides.append(f"{flags[k]} {_flag_value(k, explicit[k])} "
                             f"(recipe {recipe}: {_flag_value(k, RECIPES[recipe][k])})")
    return settings, overrides


def recipe_header(params: Dict, init_ae_iters: Optional[int] = None, cont_ae_iters: Optional[int] = None,
                  unweighted_iters: Optional[int] = None) -> List[str]:
    """Comment lines naming the recipe / refinement setting (empty while refinement is unset: the
    "legacy" recipe).

    ``init_ae_iters`` / ``cont_ae_iters`` / ``unweighted_iters`` are the explicit step overrides (None =
    not given): the header describes the EFFECTIVE steps and names every override next to the
    recipe-setting overrides already in ``params["recipe_overrides"]``."""
    if params.get("refinement") is None:
        return []
    R = REFINEMENT_OUTER_ITERS
    rec = params.get("recipe")
    out = [f"# recipe: {rec} (gpAE init --recipe {rec})" if rec else
           "# refinement set explicitly (gpAE init --refinement), no recipe"]
    cap = (f"cap fixed {params['cap_per_category']}" if params.get("cap_rule") == "fixed"
           else f"cap {params['cap_per_category']} (legacy rule)")
    rule_i, rule_c = params["rule_init_ae_iters"], params["rule_cont_ae_iters"]
    ri = rule_i if init_ae_iters is None else init_ae_iters
    rc = rule_c if cont_ae_iters is None else cont_ae_iters
    final = ri + R * rc
    if params["refinement"]:
        arm = f"refinement ON: max_outer_iters {R}, init {ri} + {R} x cont {rc} (final model = {final} steps)"
    else:
        arm = (f"refinement OFF: max_outer_iters 1, one stage of init + {R} x cont = {ri} + {R} x {rc} "
               f"= {final} steps, cont 0")
    out.append(f"#   budget {params.get('budget_rule')} | {cap} | {arm}")
    unw = final if unweighted_iters is None else unweighted_iters
    tau = f"clf_tau {params['clf_tau']} | " if "clf_tau" in params else ""
    whose = " (the final model's)" if unw == final else ""
    out.append(f"#   unweighted / MSE steps = {unw}{whose} | "
               f"min_cells_per_ctpert {params.get('min_cells_per_ctpert')} | {tau}"
               f"Gini boosts on (code default; probe.disable_boosts not written)")
    ov = list(params.get("recipe_overrides") or [])
    if init_ae_iters is not None and init_ae_iters != rule_i:
        ov.append(f"--init-ae-iters {init_ae_iters} (rule: {rule_i})")
    if cont_ae_iters is not None and cont_ae_iters != rule_c:
        ov.append(f"--cont-ae-iters {cont_ae_iters} (rule: {rule_c})")
    if unweighted_iters is not None and unweighted_iters != final:
        ov.append(f"--unweighted-iters {unweighted_iters} (rule: {final})")
    if ov:
        out.append("# explicit flags (override the recipe): " + "; ".join(ov))
    return out


def suggest_logging_params(cont_ae_iters: int) -> Dict[str, int]:
    """Fixed logging frequencies based on dataset scale."""
    if cont_ae_iters < 5000:
        return {
            "eval_freq": 200,
            "logs_freq": 100,
            "cache_freq": 500,
            "logs_freq_heavy": 100,
        }
    else:
        return {
            "eval_freq": 1000,
            "logs_freq": 500,
            "cache_freq": 2000,
            "logs_freq_heavy": 1000,
        }


# ---------------------------------------------------------------------------
# Aggregate derivation
# ---------------------------------------------------------------------------

def derive_all(stats: Dict, batch_size: int = DEFAULT_BATCH_SIZE,
               budget_scale: float = 1.0,
               budget_rule: str = DEFAULT_BUDGET_RULE,
               budget_taper_n: int = BUDGET_TAPER_N,
               unweighted_step_matched: Optional[bool] = None,
               cap_rule: str = DEFAULT_CAP_RULE,
               cap_fixed: int = DEFAULT_CAP_FIXED,
               refinement: Optional[bool] = None) -> Dict:
    """Derive all auto-settable parameters from dataset statistics.

    ``budget_scale`` scales the training budget (1.0 = the base budget B of
    :func:`scvi_equivalent_iters`). ``budget_rule`` / ``budget_taper_n`` / ``unweighted_step_matched``
    select how that budget is split and tapered -- see :func:`derive_training_budget`;
    ``budget_rule="legacy"`` is the rule without a taper.

    ``cap_rule`` / ``cap_fixed`` select the per-pair weight cap -- see
    :func:`derive_cap_per_category`; the default ``cap_rule="fixed"`` gives every dataset a cap
    of 100, ``cap_rule="legacy"`` gives 50, or 15 above 500 perturbations per cell type. The
    result records ``cap_rule``, plus ``cap_fixed`` under the fixed rule.

    ``refinement`` (default None: the rule's init / cont and no layout keys, which
    write_experiment_yaml writes as the legacy 3-iteration layout; `gpAE init` always passes its
    recipe's value, False under the "default" recipe): True/False selects an arm of
    the refinement dimension. The budget rule's init/cont (the "rule" values, kept as
    ``rule_init_ae_iters`` / ``rule_cont_ae_iters``) define the final model,
    ``final_model_iters = init + REFINEMENT_OUTER_ITERS * cont``:
      True  -> max_outer_iters 3, init / cont as the rule (init stage + 3 refined continuations);
      False -> max_outer_iters 1, init_ae_iters = final_model_iters, cont_ae_iters 0 (one u-weighted
               stage of the same total length).
    Both arms set ``unweighted_iters = final_model_iters`` (step-matched to the final model). The
    logging intervals and the NB-VAE KL warm-up stay derived from the rule (refinement-arm) values,
    never from cont 0."""
    if refinement is not None and not isinstance(refinement, bool):
        raise ValueError(f"refinement must be None, True or False, got {refinement!r}")
    alpha = derive_bonferroni_alpha(stats["N_pert_per_CT"])
    hill_n = derive_hill_n(stats["N_pairs"])
    cap = derive_cap_per_category(stats["N_pert_per_CT"], rule=cap_rule, fixed=cap_fixed)
    var_mod, se_q = derive_variance_moderation(stats["median_cells_per_pert"])
    budget = derive_training_budget(
        stats["N_cells"], batch_size=batch_size, budget_scale=budget_scale,
        budget_rule=budget_rule, budget_taper_n=budget_taper_n,
        unweighted_step_matched=unweighted_step_matched)
    init_iters, cont_iters, unw_iters = (
        budget["init_ae_iters"], budget["cont_ae_iters"], budget["unweighted_iters"])
    log_params = suggest_logging_params(cont_iters)

    # NB-VAE backbone (used only when model.backbone == nb_vae); the warm-up comes from
    # the un-tapered init in both rules (see derive_training_budget)
    beta_kl = derive_beta_kl(stats["N_cells"])
    kl_warmup_iters = budget["kl_warmup_iters"]

    # Hill midpoint for reference
    K_p = -math.log10(alpha / stats["N_genes"])

    params = {
        "bonferroni_alpha": alpha,
        "hill_n": hill_n,
        "cap_per_category": cap,
        "cap_rule": cap_rule,
        "variance_moderation": var_mod,
        "se_moderation_quantile": se_q,
        "init_ae_iters": init_iters,
        "cont_ae_iters": cont_iters,
        "unweighted_iters": unw_iters,
        "batch_size": batch_size,
        "budget_scale": budget_scale,
        "budget_rule": budget["budget_rule"],
        "budget_n_cells": budget["budget_n_cells"],
        "budget_taper_n": budget["budget_taper_n"],
        "budget_taper_s": budget["budget_taper_s"],
        "unweighted_step_matched": budget["unweighted_step_matched"],
        "beta_kl": beta_kl,
        "kl_warmup_iters": kl_warmup_iters,
        "min_cells_per_ctpert": stats.get("min_cells", DEFAULT_MIN_CELLS),
        "K_p": K_p,
        **log_params,
    }
    if cap_rule == "fixed":
        params["cap_fixed"] = cap
    if refinement is not None:
        final = init_iters + REFINEMENT_OUTER_ITERS * cont_iters
        params.update({
            "refinement": refinement,
            "max_outer_iters": REFINEMENT_OUTER_ITERS if refinement else 1,
            "rule_init_ae_iters": init_iters,
            "rule_cont_ae_iters": cont_iters,
            "final_model_iters": final,
            "init_ae_iters": init_iters if refinement else final,
            "cont_ae_iters": cont_iters if refinement else 0,
            "unweighted_iters": final,
            "unweighted_step_matched": True,
        })
    return params


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

SPARSE_QUANTILES = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
                    0.9, 0.95, 0.99]


def print_summary(stats: Dict, params: Dict) -> None:
    """Print a human-readable summary of dataset stats and derived parameters."""
    print("\n" + "=" * 70)
    print("  AUTO-DERIVED HYPERPARAMETERS")
    print("=" * 70)

    print("\n--- Dataset Statistics ---")
    print(f"  N_cells:              {stats['N_cells']:>10,}")
    print(f"  N_genes:              {stats['N_genes']:>10,}")
    print(f"  N_CT:                 {stats['N_CT']:>10}")
    print(f"  N_pert_per_CT (avg):  {stats['N_pert_per_CT']:>10}")
    print(f"  N_pairs (total):      {stats['N_pairs']:>10}")
    print(f"  Median cells/pert/CT: {stats['median_cells_per_pert']:>10}")
    print(f"  Control cells:        {stats['n_ctrl']:>10,}")
    if stats.get("pert_counts_per_ct"):
        print(f"  Perts per CT:         {stats['pert_counts_per_ct']}")

    print("\n--- Principled Parameters (auto-derived) ---")
    print(f"  bonferroni_alpha:     {params['bonferroni_alpha']:.6f}")
    print(f"    -> K_p = -log10(alpha/G) = {params['K_p']:.2f}")
    print(f"  hill_n:               {params['hill_n']:.1f}")
    print(f"  cap_per_category:     {params['cap_per_category']}")
    # extra line only under the fixed rule; a legacy-rule summary has none
    if params.get("cap_rule") == "fixed":
        legacy_cap = derive_cap_per_category(stats["N_pert_per_CT"], rule="legacy")
        print(f"    -> cap rule: fixed ({params['cap_per_category']} for every dataset; "
              f"the legacy rule gives {legacy_cap} here)")
    print(f"  variance_moderation:  {params['variance_moderation']}")
    if params["se_moderation_quantile"] is not None:
        print(f"  se_moderation_q:      {params['se_moderation_quantile']}")

    print("\n--- Training Budget (B = E x N / batch_size, E = min(round(20000/N x 400), 400) epochs) ---")
    bs = params.get("batch_size", DEFAULT_BATCH_SIZE)
    n = stats["N_cells"]
    scale = params.get("budget_scale", 1.0)
    unw = params.get("unweighted_iters", params["cont_ae_iters"])
    bench = params["init_ae_iters"] + 2 * params["cont_ae_iters"]
    scvi_ep = min(round((20000.0 / max(n, 1)) * 400.0), 400)
    print(f"  budget_scale:         {scale:g}x B      (batch_size {bs})")
    # extra lines only under the taper rule; a legacy-rule summary has none
    taper = params.get("budget_rule", "legacy") == "taper"
    if taper:
        print(f"  budget_rule:          taper    s = clip(sqrt({params['budget_taper_n']:,} / N), "
              f"0.5, 1) = {params['budget_taper_s']:.4f} at N = {n:,}")
        print(f"    -> each continuation = s x budget_scale = "
              f"{params['budget_taper_s'] * scale:.3g}x B (the line above is pre-taper)")
    if params.get("refinement") is not None:
        # recipe / --refinement path only (the legacy recipe sets no refinement)
        R = REFINEMENT_OUTER_ITERS
        fin = params["final_model_iters"]
        if params.get("recipe"):
            print(f"  recipe:               {params['recipe']}")
        for ov in params.get("recipe_overrides") or []:
            print(f"    -> explicit flag overrides the recipe: {ov}")
        print(f"  rule init / cont:     {params['rule_init_ae_iters']:>8,} / {params['rule_cont_ae_iters']:,}"
              f"   (final model = init + {R} x cont = {fin:,} iters, "
              f"{fin * bs / n:.1f} epochs, {fin * bs / 1e6:.1f}M cell-updates)")
        if params["refinement"]:
            print(f"  refinement:           ON   max_outer_iters {params['max_outer_iters']} "
                  f"(init stage + {R} refined continuations; scored = the final model)")
        else:
            print(f"  refinement:           OFF  max_outer_iters 1 (one u-weighted stage of the "
                  f"final model's length; cont 0)")
        print(f"  init_ae_iters:        {params['init_ae_iters']:>8,}")
        print(f"  cont_ae_iters:        {params['cont_ae_iters']:>8,}")
        print(f"  unweighted n_iters:   {unw:>8,}   ({unw * bs / n:.1f} epochs; E = {scvi_ep})")
        print("    -> step-matched to the final model (init + 3*cont); also the MSE baseline's n_iters")
    else:
        print(f"  init_ae_iters:        {params['init_ae_iters']:>8,}")
        print(f"  cont_ae_iters:        {params['cont_ae_iters']:>8,}")
        print(f"  unweighted n_iters:   {unw:>8,}   ({unw * bs / n:.1f} epochs; E = {scvi_ep})")
        if params.get("unweighted_step_matched"):
            print("    -> step-matched to the benchmarked latent (init + 2*cont)")
        print(f"    -> benchmarked latent (init + 2*cont) = {bench:,} iters "
              f"({bench * bs / n:.1f} epochs, {bench * bs / 1e6:.1f}M cell-updates)")

    print("\n--- NB-VAE Backbone (auto-derived; used when backbone=nb_vae) ---")
    print(f"  beta_kl:              {params['beta_kl']:.4f}")
    print(f"    -> min(1, 20000/N_cells), floor 0.02")
    print(f"  kl_warmup_iters:      {params['kl_warmup_iters']}")
    if taper:
        print(f"    -> 30% of the un-tapered (legacy-rule) init_ae_iters")

    print("\n--- Logging Frequencies ---")
    print(f"  eval_freq:            {params['eval_freq']}")
    print(f"  logs_freq:            {params['logs_freq']}")
    print(f"  cache_freq:           {params['cache_freq']}")
    print(f"  logs_freq_heavy:      {params['logs_freq_heavy']}")
    if params.get("refinement") is not None:
        print(f"    -> from the rule cont ({params['rule_cont_ae_iters']:,}) in both arms, never from cont 0")
    print("=" * 70 + "\n")
