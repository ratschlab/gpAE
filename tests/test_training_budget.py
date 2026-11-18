"""The auto-derived training budget under its two rules, pinned at fixed dataset sizes N.

The base budget is B = E x N / batch_size iterations with E = min(round(20000/N x 400), 400)
epochs. In CELL-UPDATES (epochs x N) it is constant at ~8.0e6 for any N >= 20,000, while E
falls from 205 (39k cells) to 10 (800k cells).

Two rules (``budget_rule``): "legacy" splits B as init = 0.375 x B, cont = unweighted = B;
"taper" (the default) scales each continuation by s(N) = clip(sqrt(187,500 / N), 0.5, 1) and
step-matches the unweighted baseline to the scored latent (init + 2*cont). The first half of
this file pins B and the legacy split, the second half both rules.

Run:  python -m pytest tests/test_training_budget.py -q   (from the repo root). Another
      checkout may also carry a gpae/, and an editable install points at one of them, so this
      module puts its OWN repo root first on sys.path and refuses to run against another copy.
"""
import math
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import gpae.hyperparams  # noqa: E402

if Path(gpae.hyperparams.__file__).resolve().parents[1] != _REPO:
    raise ImportError(
        f"{Path(__file__).name} must test {_REPO / 'gpae'}, but gpae was already imported "
        f"from {Path(gpae.hyperparams.__file__).resolve().parent}; run "
        f"`python -m pytest` from {_REPO}")

from gpae.hyperparams import (  # noqa: E402
    BUDGET_TAPER_N,
    DEFAULT_BATCH_SIZE,
    budget_taper_factor,
    derive_all,
    derive_training_budget,
    scvi_equivalent_iters,
    suggest_ae_iters,
)

# dataset sizes N_cells
N_800K = 799_991
N_39K = 39_081

# (init_ae_iters, cont_ae_iters, unweighted n_iters)
LEGACY_800K = (6_000, 16_000, 16_000)          # the legacy split at N_800K
REFERENCE_39K = (2_500, 17_500, 15_650)        # a reference budget at N_39K with a smaller init


def _bench(init, cont):
    """Iterations behind the benchmarked latent (all_iter3 = init + 2 continuations)."""
    return init + 2 * cont


def test_the_budget_is_constant_in_cell_updates_above_20k():
    """E x N is constant above 20,000 cells -> a constant iteration count."""
    a = scvi_equivalent_iters(N_39K)
    b = scvi_equivalent_iters(N_800K)
    assert a == b, f"budget should not depend on N above 20k, got {a} vs {b}"
    # ~8.0e6 cell-updates / 512
    assert a == 16_000


def test_legacy_split_at_800k_cells():
    init, cont, unw = suggest_ae_iters(N_800K)
    assert (init, cont, unw) == LEGACY_800K


def test_legacy_split_at_39k_cells_is_within_2pct_of_the_reference():
    """The reference puts less into init, so the totals agree to within 2%, not exactly."""
    init, cont, unw = suggest_ae_iters(N_39K)
    got, want = _bench(init, cont), _bench(*REFERENCE_39K[:2])
    assert abs(got / want - 1.0) < 0.02, f"benchmarked budget {got} vs reference {want}"
    # the single-AE baseline is within 2.5% of the reference's
    assert abs(unw / REFERENCE_39K[2] - 1.0) < 0.025


def test_legacy_unweighted_is_one_base_budget():
    """Under the legacy split the single-AE baseline runs exactly B."""
    for n in (N_39K, N_800K, 100_000):
        _, _, unw = suggest_ae_iters(n)
        assert unw == scvi_equivalent_iters(n)


@pytest.mark.parametrize("n,expected_epochs", [(N_39K, 205), (N_800K, 10), (100_000, 80)])
def test_legacy_unweighted_runs_e_epochs(n, expected_epochs):
    """Converted back to epochs, the single-AE budget lands on E = min(round(20000/N x 400), 400)."""
    _, _, unw = suggest_ae_iters(n)
    epochs = unw * DEFAULT_BATCH_SIZE / n
    assert math.isclose(epochs, expected_epochs, rel_tol=0.05)


def test_budget_scale_is_linear():
    full = scvi_equivalent_iters(N_800K, scale=1.0)
    for s in (0.25, 0.5):
        assert math.isclose(scvi_equivalent_iters(N_800K, scale=s) / full, s, rel_tol=0.05)


def test_batch_size_changes_iters_not_compute():
    """Halving the batch doubles the iterations (same cell-updates)."""
    a = scvi_equivalent_iters(N_800K, batch_size=512)
    b = scvi_equivalent_iters(N_800K, batch_size=256)
    assert math.isclose(b / a, 2.0, rel_tol=0.05)


def test_small_dataset_uses_the_400_epoch_cap():
    """Below 20,000 cells E is capped at 400 epochs, so the budget shrinks with N."""
    n = 5_000
    _, _, unw = suggest_ae_iters(n)
    assert math.isclose(unw * DEFAULT_BATCH_SIZE / n, 400, rel_tol=0.10)


# ---------------------------------------------------------------------------
# budget_rule: "legacy" vs "taper" (default)
# ---------------------------------------------------------------------------

N_751K = 750_644       # above 4 x BUDGET_TAPER_N, so the taper factor is at its 0.5 floor
N_24K = 23_550
N_126K = 125_900

# derive_all(..., budget_rule="legacy"), keyed by (N, budget_scale):
#   (init, cont, unweighted, kl_warmup, eval_freq)
LEGACY = {
    (N_751K, 1.0): (6000, 16000, 16000, 1800, 1000),
    (N_751K, 0.5): (3000, 8000, 8000, 900, 1000),
    (N_751K, 0.25): (2000, 4000, 4000, 600, 200),
    (N_24K, 1.0): (6000, 16000, 16000, 1800, 1000),
    (N_24K, 0.5): (3000, 8000, 8000, 900, 1000),
    (N_24K, 0.25): (2000, 4000, 4000, 600, 200),
    (N_39K, 1.0): (6000, 16000, 16000, 1800, 1000),
    (N_39K, 0.5): (3000, 8000, 8000, 900, 1000),
    (N_39K, 0.25): (2000, 4000, 4000, 600, 200),
    (N_126K, 1.0): (6000, 16000, 16000, 1800, 1000),
    (N_126K, 0.5): (3000, 8000, 8000, 900, 1000),
    (N_126K, 0.25): (2000, 4000, 4000, 600, 200),
    (N_800K, 1.0): (6000, 16000, 16000, 1800, 1000),
    (5_000, 1.0): (2000, 4000, 4000, 600, 200),
    (5_000, 0.25): (1000, 1000, 1000, 300, 200),
}
BETA_KL = {N_751K: 0.0266, N_24K: 0.8493, N_39K: 0.5118, N_126K: 0.1589,
           N_800K: 0.025, 5_000: 1.0}

# Reference budgets at N_751K, at the full continuation and at half of it:
# (init, cont, unweighted.n_iters, kl_warmup_iters, beta_kl)
REF_1X = (6000, 16000, 16000, 1800, 0.0266)
REF_0P5X = (3000, 8000, 8000, 1800, 0.0266)


def _stats(n):
    return dict(N_cells=n, N_genes=2000, N_pert_per_CT=100, N_pairs=300,
                median_cells_per_pert=100, n_ctrl=1000, min_cells=76)


def _row(p):
    return (p["init_ae_iters"], p["cont_ae_iters"], p["unweighted_iters"],
            p["kl_warmup_iters"], p["eval_freq"])


@pytest.mark.parametrize("key", sorted(LEGACY))
def test_legacy_rule_gives_the_pinned_budgets(key):
    n, scale = key
    p = derive_all(_stats(n), budget_scale=scale, budget_rule="legacy")
    assert _row(p) == LEGACY[key]
    assert p["beta_kl"] == BETA_KL[n]
    # and suggest_ae_iters gives the same split
    assert suggest_ae_iters(n, budget_scale=scale) == LEGACY[key][:3]


def test_legacy_gives_the_1x_reference():
    b = derive_training_budget(N_751K, budget_rule="legacy")
    got = (b["init_ae_iters"], b["cont_ae_iters"], b["unweighted_iters"],
           b["kl_warmup_iters"], derive_all(_stats(N_751K), budget_rule="legacy")["beta_kl"])
    assert got == REF_1X


def test_taper_gives_the_0p5x_reference_except_the_unweighted_length():
    """At N_751K the taper (s = 0.5) gives the half-continuation reference, apart from the
    unweighted run: the reference runs one continuation (8,000), the taper init + 2*cont."""
    p = derive_all(_stats(N_751K))
    assert (p["init_ae_iters"], p["cont_ae_iters"]) == REF_0P5X[:2]
    assert (p["kl_warmup_iters"], p["beta_kl"]) == REF_0P5X[3:]
    assert p["unweighted_iters"] == 19_000 != REF_0P5X[2]
    q = derive_all(_stats(N_751K), unweighted_step_matched=False)
    assert _row(q)[:4] == REF_0P5X[:4]


@pytest.mark.parametrize("n,expected", [
    (N_751K, (3000, 8000, 19000, 1800)),
    (N_24K, (6000, 16000, 38000, 1800)),
    (N_126K, (6000, 16000, 38000, 1800)),
    (N_39K, (6000, 16000, 38000, 1800)),
])
def test_taper_is_the_default_and_gives_the_required_budgets(n, expected):
    p = derive_all(_stats(n))
    assert p["budget_rule"] == "taper"
    assert _row(p)[:4] == expected
    assert p["beta_kl"] == BETA_KL[n]
    assert p["budget_n_cells"] == n and p["budget_taper_n"] == BUDGET_TAPER_N


def test_taper_scored_budget_at_39k_cells_is_within_2pct_of_the_reference():
    b = derive_training_budget(N_39K)
    # 37,500 = init + 2*cont of REFERENCE_39K
    assert abs(_bench(b["init_ae_iters"], b["cont_ae_iters"]) / 37_500 - 1.0) < 0.02


def test_taper_unweighted_is_step_matched_to_the_scored_latent():
    for n in (N_24K, N_39K, N_126K, N_751K, 5_000):
        b = derive_training_budget(n)
        assert b["unweighted_step_matched"] is True
        assert b["unweighted_iters"] == _bench(b["init_ae_iters"], b["cont_ae_iters"])


def test_kl_warmup_comes_from_the_untapered_init():
    for n in (N_751K, N_24K, N_39K, N_126K):
        for scale in (1.0, 0.5, 0.25):
            t = derive_training_budget(n, budget_scale=scale)
            l = derive_training_budget(n, budget_scale=scale, budget_rule="legacy")
            assert t["kl_warmup_iters"] == l["kl_warmup_iters"]


def test_taper_factor_shape():
    assert budget_taper_factor(N_39K) == 1.0
    assert budget_taper_factor(BUDGET_TAPER_N) == 1.0
    assert budget_taper_factor(4 * BUDGET_TAPER_N) == 0.5
    assert budget_taper_factor(N_751K) == 0.5            # 0.49979 before the floor
    assert budget_taper_factor(10 * BUDGET_TAPER_N) == 0.5
    assert math.isclose(budget_taper_factor(2 * BUDGET_TAPER_N), math.sqrt(0.5))
    # a larger taper_n postpones the taper
    assert budget_taper_factor(N_751K, budget_taper_n=750_644) == 1.0


def test_taper_budget_scale_enters_as_in_legacy_then_the_taper():
    """cont = round_1000(s * B_scaled), B_scaled = the legacy (scaled, rounded) cont."""
    b = derive_training_budget(N_751K, budget_scale=0.5)
    assert (b["init_ae_iters"], b["cont_ae_iters"], b["unweighted_iters"]) == (2000, 4000, 10000)
    b = derive_training_budget(N_24K, budget_scale=0.5)
    assert (b["init_ae_iters"], b["cont_ae_iters"], b["unweighted_iters"]) == (3000, 8000, 19000)


@pytest.mark.parametrize("scale", [0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
def test_taper_equals_legacy_init_cont_wherever_s_is_1(scale):
    """Up to budget_taper_n cells the taper is inert at ANY budget_scale: only the unweighted
    length differs. Rounding budget_scale*s*B in one step would break this, e.g. at N=1,970
    for 0.75x and N=1,000 for 1.5x."""
    for n in [1, 999, 1_000, 1_970, 5_000, 19_999, 20_000, 20_001, N_24K, N_39K,
              N_126K, BUDGET_TAPER_N] + list(range(500, 187_500, 3_217)):
        t = derive_training_budget(n, budget_scale=scale)
        l = derive_training_budget(n, budget_scale=scale, budget_rule="legacy")
        assert t["budget_taper_s"] == 1.0
        assert (t["init_ae_iters"], t["cont_ae_iters"]) == (l["init_ae_iters"], l["cont_ae_iters"])


def test_step_matching_can_be_toggled_under_either_rule():
    l = derive_training_budget(N_751K, budget_rule="legacy", unweighted_step_matched=True)
    assert l["unweighted_iters"] == 6000 + 2 * 16000
    t = derive_training_budget(N_751K, unweighted_step_matched=False)
    assert t["unweighted_iters"] == t["cont_ae_iters"] == 8000


def test_unknown_rule_is_refused():
    with pytest.raises(ValueError, match="budget_rule"):
        derive_training_budget(N_751K, budget_rule="halve")


def _write(tmp_path, name, params, backbone="nb_vae", **overrides):
    from gpae.config import write_experiment_yaml
    out = tmp_path / f"{name}.yaml"
    write_experiment_yaml(
        params=params, experiment_name="exp", data_raw_path="d.h5ad",
        data_processed_dir=".", data_processed_file_name="d.h5ad", u_column="umi_rank_z",
        guide_column="g", perturbation_column="p", cell_types=["A"], cell_type_column="ct",
        control_condition="ctrl", output_path=str(out), backbone=backbone, **overrides)
    return out.read_text()


BUDGET_RULE_KEYS = ("budget_rule", "budget_n_cells", "budget_taper_n", "budget_taper_s",
                    "unweighted_step_matched")


OVERRIDES = [{}, {"init_ae_iters": 500}, {"cont_ae_iters": 700},
             {"init_ae_iters": 500, "cont_ae_iters": 700}, {"unweighted_iters": 1234}]


@pytest.mark.parametrize("ov", OVERRIDES)
@pytest.mark.parametrize("backbone", ["hurdle_crps", "nb_vae", "mse"])
def test_legacy_config_is_byte_identical_without_the_budget_rule_keys(tmp_path, backbone, ov):
    """A legacy-rule params dict writes the same config with or without the budget-rule keys
    (with or without init/cont/unweighted overrides)."""
    p = derive_all(_stats(N_751K), budget_rule="legacy")
    bare = {k: v for k, v in p.items() if k not in BUDGET_RULE_KEYS}
    new_text = _write(tmp_path, "new", p, backbone, **ov)
    assert new_text == _write(tmp_path, "bare", bare, backbone, **ov)
    assert "budget rule" not in new_text and "step-matched" not in new_text


def test_taper_config_records_the_rule_and_its_inputs(tmp_path):
    text = _write(tmp_path, "taper", derive_all(_stats(N_751K)))
    assert "# budget rule 'taper' at N = 750,644: s = clip(sqrt(187,500 / N), 0.5, 1) = 0.5000" in text
    assert "  init_ae_iters: 3000\n  cont_ae_iters: 8000" in text
    assert ("# step-matched to the scored latent all_iter3 (init + 2*cont = 3000 + 2*8000)\n"
            "  n_iters: 19000") in text
    assert "kl_warmup_iters: 1800" in text and "beta_kl: 0.0266" in text
    assert "overriding" not in text


@pytest.mark.parametrize("backbone", ["hurdle_crps", "nb_vae", "mse"])
def test_taper_unweighted_follows_init_cont_overrides(tmp_path, backbone):
    """Under taper the step-matched length uses the EFFECTIVE init/cont, not the derived 19000."""
    import yaml
    p = derive_all(_stats(N_751K))
    for ov, want in [({"init_ae_iters": 500, "cont_ae_iters": 700}, 500 + 2 * 700),
                     ({"init_ae_iters": 500}, 500 + 2 * 8000),
                     ({"cont_ae_iters": 700}, 3000 + 2 * 700)]:
        text = _write(tmp_path, "ov", p, backbone, **ov)
        cfg = yaml.safe_load(text)
        got = cfg["train_params"]["n_iters"] if backbone == "mse" else cfg["unweighted"]["n_iters"]
        assert got == want
        init, cont = ov.get("init_ae_iters", 3000), ov.get("cont_ae_iters", 8000)
        assert f"(init + 2*cont = {init} + 2*{cont})\n  n_iters: {want}" in text
        assert "overriding the values this rule derives" in text
        assert "init = 0.375 x cont" not in text


@pytest.mark.parametrize("backbone", ["hurdle_crps", "nb_vae", "mse"])
def test_taper_explicit_unweighted_iters_wins_and_drops_the_step_note(tmp_path, backbone):
    import yaml
    text = _write(tmp_path, "unw", derive_all(_stats(N_751K)), backbone, unweighted_iters=1234)
    cfg = yaml.safe_load(text)
    got = cfg["train_params"]["n_iters"] if backbone == "mse" else cfg["unweighted"]["n_iters"]
    assert got == 1234 and "step-matched" not in text


def test_taper_mse_config_marks_its_step_matched_length(tmp_path):
    text = _write(tmp_path, "mse", derive_all(_stats(N_24K)), backbone="mse")
    assert ("  # step-matched to the scored latent all_iter3 (init + 2*cont = 6000 + 2*16000)\n"
            "  n_iters: 38000") in text


def _parse_init(monkeypatch, *extra):
    from gpae import cli
    seen = {}
    monkeypatch.setattr(cli, "cmd_init", lambda a: seen.setdefault("args", a))
    monkeypatch.setattr(sys, "argv", ["gpAE", "init", "--h5ad", "x.h5ad",
                                      "--cell-type-column", "ct", "--perturbation-column", "p",
                                      "--control-condition", "ctrl", "--cell-types", "A",
                                      *extra])
    cli.main()
    return seen["args"]


def test_cli_defaults_to_taper(monkeypatch):
    a = _parse_init(monkeypatch)
    assert (a.budget_rule, a.budget_taper_n) == ("taper", BUDGET_TAPER_N)


def test_cli_accepts_legacy_and_a_custom_taper_n(monkeypatch):
    a = _parse_init(monkeypatch, "--budget-rule", "legacy", "--budget-taper-n", "300000")
    assert (a.budget_rule, a.budget_taper_n) == ("legacy", 300_000)


def test_cli_refuses_an_unknown_rule(monkeypatch):
    with pytest.raises(SystemExit):
        _parse_init(monkeypatch, "--budget-rule", "halve")
