"""The per-pair weight cap (probe.cap_per_category) comes from a rule, chosen by ``cap_rule``.

The cap is how many genes one (cell type, perturbation) pair may carry at the full W_max weight
before its weights are rescaled: B_max = cap_per_category * (W_max - 1).

Two rules: "fixed" (the default) gives every dataset the same cap (``cap_fixed``, default 100).
"legacy" gives 50, or 15 when there are > 500 perturbations per cell type; it is what
``cap_rule="legacy"`` and ``gpAE init --recipe legacy`` select.

The CLI section also pins that ``gpAE init --recipe paper`` is a hidden alias of
``--recipe default``. The last section pins the legacy path with digests of derive_all +
print_summary + every backbone's YAML on synthetic stats, and of `gpAE init --recipe legacy` end
to end on a synthetic h5ad.

Run:  python -m pytest tests/test_cap_rule.py -q   (from the repo root). Like
      tests/test_training_budget.py, this module puts its OWN repo root first on sys.path and
      refuses to run against another copy of gpae.
"""
import contextlib
import difflib
import hashlib
import io
import json
import os
import re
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

from gpae.config import VALID_BACKBONES  # noqa: E402
from gpae.hyperparams import (  # noqa: E402
    CAP_RULES,
    DEFAULT_CAP_FIXED,
    DEFAULT_CAP_RULE,
    derive_all,
    derive_cap_per_category,
    print_summary,
)

W_MAX = 1000                                     # probe.mask_weight in every generated config
B_MAX = {15: 14_985, 50: 49_950, 100: 99_900}    # cap * (W_MAX - 1)


def _stats(n_pert, n_cells=125_900, n_ct=3):
    return dict(N_cells=n_cells, N_genes=5_000, N_CT=n_ct, N_pert_per_CT=n_pert,
                N_pairs=n_ct * n_pert, median_cells_per_pert=100, n_ctrl=1000, min_cells=76)


def _yaml(tmp_path, params, backbone="hurdle_crps", name="exp"):
    """The experiment YAML gpAE init writes for these params, as text."""
    from gpae.config import write_experiment_yaml
    out = tmp_path / f"{name}_{backbone}.yaml"
    with contextlib.redirect_stdout(io.StringIO()):
        write_experiment_yaml(
            params=params, experiment_name="exp", data_raw_path="d.h5ad",
            data_processed_dir=".", data_processed_file_name="d.h5ad", u_column="umi_rank_z",
            guide_column="g", perturbation_column="p", cell_types=["A"],
            cell_type_column="ct", control_condition="ctrl", output_path=str(out),
            backbone=backbone)
    return out.read_text()


# ---------------------------------------------------------------------------
# legacy: 50, or 15 above 500 perturbations per cell type
# ---------------------------------------------------------------------------

# derive_cap_per_category under the legacy rule
LEGACY_CAP = {0: 50, 1: 50, 50: 50, 499: 50, 500: 50, 501: 15, 502: 15, 524: 15,
              1_000: 15, 2_000: 15, 10_000: 15}


def test_fixed_is_the_default():
    assert (CAP_RULES, DEFAULT_CAP_RULE, DEFAULT_CAP_FIXED) == (("legacy", "fixed"), "fixed", 100)


@pytest.mark.parametrize("n_pert", sorted(LEGACY_CAP))
def test_the_default_rule_gives_every_dataset_100(n_pert):
    assert derive_cap_per_category(n_pert) == 100 == derive_cap_per_category(n_pert, rule="fixed")


@pytest.mark.parametrize("n_pert,cap", sorted(LEGACY_CAP.items()))
def test_legacy_gives_the_pinned_caps(n_pert, cap):
    assert derive_cap_per_category(n_pert, rule="legacy") == cap
    assert derive_cap_per_category(n_pert, "legacy", 7) == cap       # fixed is not read


def test_legacy_boundary_is_strictly_above_500():
    """500 perturbations per cell type get 50; 501 get 15."""
    assert [derive_cap_per_category(n, rule="legacy") for n in (499, 500, 501, 502)] == [50, 50, 15, 15]
    assert all(derive_cap_per_category(n, rule="legacy") == (15 if n > 500 else 50) for n in range(5_001))


# ---------------------------------------------------------------------------
# fixed: the requested cap, whatever the dataset
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_pert", [0, 1, 50, 500, 501, 524, 2_000, 100_000])
@pytest.mark.parametrize("fixed", [1, 15, 50, 100, 250])
def test_fixed_gives_the_requested_cap_for_small_and_large_n(n_pert, fixed):
    got = derive_cap_per_category(n_pert, rule="fixed", fixed=fixed)
    assert got == fixed and type(got) is int


@pytest.mark.parametrize("n_pert", [1, 500, 501, 2_000])
def test_fixed_defaults_to_100(n_pert):
    assert derive_cap_per_category(n_pert, rule="fixed") == 100


def test_fixed_accepts_a_numpy_integer_and_returns_a_plain_int():
    np = pytest.importorskip("numpy")
    got = derive_cap_per_category(10, rule="fixed", fixed=np.int64(100))
    assert got == 100 and type(got) is int


# ---------------------------------------------------------------------------
# invalid rule / cap
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["Fixed", "auto", "taper", "", None])
def test_an_unknown_rule_is_refused(bad):
    with pytest.raises(ValueError, match="cap_rule"):
        derive_cap_per_category(100, rule=bad)
    with pytest.raises(ValueError, match="cap_rule"):
        derive_all(_stats(100), cap_rule=bad)


@pytest.mark.parametrize("bad", [0, -1, -100, 1.5, 100.0, "100", None, True, False])
def test_an_invalid_fixed_cap_is_refused(bad):
    with pytest.raises(ValueError, match="cap_fixed"):
        derive_cap_per_category(100, rule="fixed", fixed=bad)
    with pytest.raises(ValueError, match="cap_fixed"):
        derive_all(_stats(100), cap_rule="fixed", cap_fixed=bad)


def test_legacy_never_reads_the_fixed_cap_so_cannot_fail_on_it():
    assert derive_cap_per_category(100, "legacy", fixed=0) == 50
    assert derive_all(_stats(100), cap_rule="legacy", cap_fixed=0)["cap_per_category"] == 50


# ---------------------------------------------------------------------------
# derive_all: threading and recording
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_pert,legacy", [(50, 50), (500, 50), (501, 15), (2_000, 15)])
def test_derive_all_threads_the_rule_and_records_it(n_pert, legacy):
    d = derive_all(_stats(n_pert), cap_rule="legacy")
    assert (d["cap_per_category"], d["cap_rule"]) == (legacy, "legacy") and "cap_fixed" not in d
    f = derive_all(_stats(n_pert), cap_rule="fixed")
    assert (f["cap_per_category"], f["cap_rule"], f["cap_fixed"]) == (100, "fixed", 100)
    assert derive_all(_stats(n_pert)) == f                           # the default rule
    g = derive_all(_stats(n_pert), cap_rule="fixed", cap_fixed=50)
    assert (g["cap_per_category"], g["cap_rule"], g["cap_fixed"]) == (50, "fixed", 50)


@pytest.mark.parametrize("n_pert", [50, 501])
@pytest.mark.parametrize("budget_rule", ["taper", "legacy"])
def test_the_fixed_rule_changes_nothing_but_the_cap(n_pert, budget_rule):
    leg = derive_all(_stats(n_pert), budget_rule=budget_rule, cap_rule="legacy")
    fix = derive_all(_stats(n_pert), budget_rule=budget_rule, cap_rule="fixed")
    assert {k for k in leg.keys() | fix.keys() if leg.get(k) != fix.get(k)} == {
        "cap_per_category", "cap_rule", "cap_fixed"}


@pytest.mark.parametrize("n_pert,legacy", [(500, 50), (501, 15)])
def test_the_summary_names_the_fixed_rule_and_what_legacy_would_give(n_pert, legacy):
    def summary(p):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            print_summary(_stats(n_pert), p)
        return buf.getvalue()
    leg = summary(derive_all(_stats(n_pert), cap_rule="legacy"))
    fix = summary(derive_all(_stats(n_pert), cap_rule="fixed"))
    assert "cap rule" not in leg
    assert fix == leg.replace(
        f"  cap_per_category:     {legacy}\n",
        f"  cap_per_category:     100\n"
        f"    -> cap rule: fixed (100 for every dataset; the legacy rule gives {legacy} here)\n")


# ---------------------------------------------------------------------------
# B_max consistency
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_pert,kw,cap", [
    (500, {"cap_rule": "legacy"}, 50), (501, {"cap_rule": "legacy"}, 15),
    (500, {"cap_rule": "fixed"}, 100), (501, {"cap_rule": "fixed"}, 100), (501, {}, 100),
    (501, {"cap_rule": "fixed", "cap_fixed": 50}, 50),
])
@pytest.mark.parametrize("backbone", VALID_BACKBONES)
def test_b_max_is_the_rules_cap_times_w_max_minus_1(tmp_path, n_pert, kw, cap, backbone):
    """The config carries the rule's cap, W_max = mask_weight = 1000 and no hill_B_max
    override, so the pipeline's B_max is cap * 999: 99,900 at the fixed 100."""
    yaml = pytest.importorskip("yaml")
    probe = yaml.safe_load(_yaml(tmp_path, derive_all(_stats(n_pert), **kw), backbone))["probe"]
    assert probe["cap_per_category"] == cap
    assert probe["mask_weight"] == W_MAX and probe["hill_B_max"] is None
    assert probe["cap_per_category"] * (probe["mask_weight"] - 1) == B_MAX[cap]


def test_the_pipeline_derives_b_max_from_the_cap_and_mask_weight():
    """...and B_max = cap * (W_max - 1) is what the trainer computes, at both of its sites."""
    src = (_REPO / "gpae" / "scripts" / "train_gpae.py").read_text()
    assert re.search(r'mask_alpha_target\s*=\s*float\(getattr\(cfg\.probe,\s*"mask_weight"', src)
    assert re.search(r'cap_per_category\s*=\s*int\(getattr\(cfg\.probe,\s*"cap_per_category"', src)
    assert re.search(r"hill_B_max_cfg\s*=\s*getattr\(cfg\.probe,\s*\"hill_B_max\",\s*None\)", src)
    assert len(re.findall(r"b_max_eff\s*=\s*float\(cap_per_category\)\s*\*\s*"
                          r"\(mask_alpha_target\s*-\s*1\.0\)", src)) == 2


# ---------------------------------------------------------------------------
# config.py: the rule is written next to the cap (fixed only)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("backbone", VALID_BACKBONES)
def test_a_fixed_config_records_the_rule_next_to_the_cap(tmp_path, backbone):
    text = _yaml(tmp_path, derive_all(_stats(501), cap_rule="fixed"), backbone)
    assert "  # cap rule: fixed (100)\n  cap_per_category: 100\n" in text
    assert text.count("cap rule") == 1


@pytest.mark.parametrize("backbone", VALID_BACKBONES)
def test_a_legacy_config_is_byte_identical_without_the_cap_rule_key(tmp_path, backbone):
    """A legacy-rule params dict writes the same config with or without its cap_rule key."""
    for n_pert in (500, 501):
        for budget_rule in ("taper", "legacy"):
            p = derive_all(_stats(n_pert), budget_rule=budget_rule, cap_rule="legacy")
            bare = {k: v for k, v in p.items() if k != "cap_rule"}
            new_text = _yaml(tmp_path, p, backbone, "new")
            assert new_text == _yaml(tmp_path, bare, backbone, "bare")
            assert "cap rule" not in new_text


@pytest.mark.parametrize("backbone", VALID_BACKBONES)
@pytest.mark.parametrize("n_pert,legacy", [(500, 50), (501, 15)])
def test_fixed_and_legacy_configs_differ_only_in_the_cap_lines(tmp_path, backbone, n_pert, legacy):
    leg = _yaml(tmp_path, derive_all(_stats(n_pert), cap_rule="legacy"), backbone, "leg").splitlines()
    fix = _yaml(tmp_path, derive_all(_stats(n_pert)), backbone, "fix").splitlines()     # the default: fixed
    ops = difflib.SequenceMatcher(a=leg, b=fix, autojunk=False).get_opcodes()
    assert [(t, leg[i1:i2], fix[j1:j2]) for t, i1, i2, j1, j2 in ops if t != "equal"] == [
        ("replace", [f"  cap_per_category: {legacy}"],
         ["  # cap rule: fixed (100)", "  cap_per_category: 100"])]


# ---------------------------------------------------------------------------
# CLI: gpAE init --cap-rule / --cap-fixed
# ---------------------------------------------------------------------------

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


def test_cli_defaults_to_fixed_100_and_the_legacy_recipe_to_legacy(monkeypatch):
    a = _parse_init(monkeypatch)
    assert (a.cap_rule, a.cap_fixed) == ("fixed", 100)      # the default recipe
    b = _parse_init(monkeypatch, "--recipe", "legacy")
    assert (b.cap_rule, b.cap_fixed) == ("legacy", 100)     # cap_fixed is not read under legacy


def test_paper_is_a_hidden_alias_of_the_default_recipe(monkeypatch, tmp_path, capsys):
    """`gpAE init --recipe paper` writes what `--recipe default` writes; --help lists only
    default and legacy."""
    from gpae.hyperparams import resolve_recipe
    assert resolve_recipe("paper", {"min_cells": 2}) == resolve_recipe("default", {"min_cells": 2})
    y, out = _run_init(monkeypatch, tmp_path / "alias", 50, "hurdle_crps", "--recipe", "paper")
    assert (y, out) == _run_init(monkeypatch, tmp_path / "default", 50, "hurdle_crps",
                                 "--recipe", "default")
    assert "# recipe: default (gpAE init --recipe default)\n" in y
    with pytest.raises(SystemExit) as e:
        _parse_init(monkeypatch, "--help")
    help_text = capsys.readouterr().out
    assert e.value.code == 0 and "--recipe {default,legacy}" in help_text and "paper" not in help_text


def test_cli_fixed_defaults_to_100(monkeypatch):
    a = _parse_init(monkeypatch, "--cap-rule", "fixed")
    assert (a.cap_rule, a.cap_fixed) == ("fixed", 100)


@pytest.mark.parametrize("cap", ["1", "50", "100", "250"])
def test_cli_fixed_takes_the_requested_cap_in_either_flag_order(monkeypatch, cap):
    a = _parse_init(monkeypatch, "--cap-rule", "fixed", "--cap-fixed", cap)
    assert (a.cap_rule, a.cap_fixed) == ("fixed", int(cap))
    b = _parse_init(monkeypatch, "--cap-fixed", cap, "--cap-rule", "fixed")
    assert (b.cap_rule, b.cap_fixed) == ("fixed", int(cap))


@pytest.mark.parametrize("extra", [("--recipe", "legacy", "--cap-fixed", "100"),
                                   ("--cap-rule", "legacy", "--cap-fixed", "50")])
def test_cli_refuses_cap_fixed_without_the_fixed_rule(monkeypatch, capsys, extra):
    with pytest.raises(SystemExit) as e:
        _parse_init(monkeypatch, *extra)
    assert e.value.code == 2
    assert "--cap-fixed requires --cap-rule fixed" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [("--cap-rule", "fixed", "--cap-fixed", "0"),
                                   ("--cap-rule", "fixed", "--cap-fixed", "-5"),
                                   ("--cap-rule", "fixed", "--cap-fixed", "1.5"),
                                   ("--cap-rule", "fixed", "--cap-fixed", "abc"),
                                   ("--cap-rule", "auto"),
                                   ("--cap-rule", "Fixed")])
def test_cli_refuses_bad_values(monkeypatch, extra):
    with pytest.raises(SystemExit) as e:
        _parse_init(monkeypatch, *extra)
    assert e.value.code == 2


def test_other_subcommands_carry_no_cap_flags(monkeypatch):
    from gpae import cli
    seen = {}
    monkeypatch.setattr(cli, "cmd_train", lambda a: seen.setdefault("args", a))
    monkeypatch.setattr(sys, "argv", ["gpAE", "train", "--experiment", "x"])
    cli.main()
    assert not hasattr(seen["args"], "cap_rule")


# ---------------------------------------------------------------------------
# Snapshot of the legacy path (`--recipe legacy`)
# ---------------------------------------------------------------------------
# The digests below are the output of the helpers that follow. Regenerate them only for a
# deliberate change to what the legacy path derives, prints or writes.

# synthetic datasets: (name, N_cells, N_genes, N_CT, N_pert_per_CT, median cells/pair, min_cells)
SNAP_CASES = [
    ("one_pert", 5_000, 2_000, 1, 1, 300, 75),
    ("sim", 23_550, 2_000, 3, 50, 150, 76),
    ("b499", 125_900, 5_000, 3, 499, 100, 76),
    ("b500", 125_900, 5_000, 3, 500, 100, 76),
    ("b501", 125_900, 5_000, 3, 501, 100, 76),
    ("n524", 300_000, 9_000, 1, 524, 250, 76),
    ("large", 750_644, 9_000, 3, 2_000, 90, 76),
]


def _snap_stats(name, n_cells, n_genes, n_ct, n_pert, median, min_cells):
    return dict(N_cells=n_cells, N_genes=n_genes, N_CT=n_ct, N_pert_per_CT=n_pert,
                N_pairs=n_ct * n_pert, median_cells_per_pert=median, n_ctrl=1000,
                pert_counts_per_ct=[n_pert] * n_ct, min_cells=min_cells)


def _canon_params(p):
    """derive_all output as canonical text. cap_rule -- the one key the cap rule adds on the
    default path -- is dropped; floats go to 12 significant digits so that a libm ULP on
    another machine cannot flip a digest."""
    return json.dumps({k: (format(v, ".12g") if isinstance(v, float) else v)
                       for k, v in p.items() if k != "cap_rule"}, sort_keys=True)


def _yaml_text(params, backbone, out_dir):
    from gpae.config import write_experiment_yaml
    out = Path(out_dir) / f"snap_{backbone}.yaml"
    with contextlib.redirect_stdout(io.StringIO()):
        write_experiment_yaml(
            params=params, experiment_name="snap", data_raw_path="d.h5ad",
            data_processed_dir=".", data_processed_file_name="d.h5ad", u_column="umi_rank_z",
            guide_column="g", perturbation_column="p", cell_types=["A", "B"],
            cell_type_column="ct", control_condition="ctrl", output_path=str(out),
            backbone=backbone)
    return out.read_text()


def _digest(*parts):
    return hashlib.sha256("\x00".join(parts).encode()).hexdigest()[:16]


def _case_digest(stats, out_dir, **derive_kw):
    """One digest over everything the derivation produces for one dataset: the params dict,
    the printed summary and the experiment YAML of every backbone config.py can write."""
    from gpae.config import VALID_BACKBONES
    from gpae.hyperparams import derive_all, print_summary
    p = derive_all(stats, **derive_kw)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_summary(stats, p)
    return _digest(_canon_params(p), buf.getvalue(),
                   *[_yaml_text(p, bb, out_dir) for bb in VALID_BACKBONES])


def _snap_h5ad(path, n_pert):
    """Two cell types x n_pert perturbations x 2 cells, plus 20 controls each; 5 genes."""
    import anndata as ad
    import numpy as np
    import pandas as pd
    ct, pert = [], []
    for c in ("CT0", "CT1"):
        for k in range(n_pert):
            ct += [c, c]
            pert += [f"g{k:04d}", f"g{k:04d}"]
        ct += [c] * 20
        pert += ["ctrl"] * 20
    obs = pd.DataFrame({"ct": ct, "p": pert}, index=[f"c{i}" for i in range(len(ct))])
    ad.AnnData(np.zeros((len(ct), 5), dtype="float32"), obs=obs).write_h5ad(path)


def _init_argv(h5ad, backbone, *extra):
    return ["gpAE", "init", "--h5ad", str(h5ad), "--cell-type-column", "ct",
            "--perturbation-column", "p", "--control-condition", "ctrl",
            "--cell-types", "CT0", "CT1", "--name", "snap", "--min-cells", "2",
            "--data-raw-path", "d.h5ad", "--data-processed-dir", ".",
            "--data-processed-file-name", "d.h5ad", "--backbone", backbone, *extra]


def _mask(text, root):
    for r in sorted({str(root), os.path.realpath(str(root))}, key=len, reverse=True):
        text = text.replace(r, "<TMP>")
    return text


# _case_digest with cap_rule="legacy": "default" = the default (taper) budget rule,
# "legacy" = budget_rule="legacy".
SNAP_DIGESTS = {
    ("one_pert", "default"): "4d92ed94d46dd1fe",
    ("one_pert", "legacy"): "e5766338d1268eeb",
    ("sim", "default"): "869abf52ee3f2835",
    ("sim", "legacy"): "6aff2ec68a8624a8",
    ("b499", "default"): "a43755e4112e0c46",
    ("b499", "legacy"): "0da686a5b9a12122",
    ("b500", "default"): "66e6d176dfe630fd",
    ("b500", "legacy"): "15d31486de7d5a12",
    ("b501", "default"): "f6cb751e30ca758e",
    ("b501", "legacy"): "6980582100e49797",
    ("n524", "default"): "4102b9a5c7e52c7d",
    ("n524", "legacy"): "5abcdee47883b819",
    ("large", "default"): "1999ad0970bd64c7",
    ("large", "legacy"): "4d1e938e8560ddb7",
}
# _digest(experiment YAML, masked stdout) of `gpAE init --recipe legacy`
INIT_DIGESTS = {
    (500, "hurdle_crps"): "ff92ad4040452606",
    (500, "nb_vae"): "246c1327f8893028",
    (501, "hurdle_crps"): "c00fe5c85c5ca49e",
    (501, "nb_vae"): "13da4a4641be86dc",
}


@pytest.mark.parametrize("case", SNAP_CASES, ids=[c[0] for c in SNAP_CASES])
@pytest.mark.parametrize("budget", ["default", "legacy"])
def test_the_legacy_derivation_matches_its_digest(tmp_path, case, budget):
    st = _snap_stats(*case)
    kw = {} if budget == "default" else {"budget_rule": "legacy"}
    want = SNAP_DIGESTS[(case[0], budget)]
    assert _case_digest(st, tmp_path, cap_rule="legacy", **kw) == want
    p = derive_all(st, cap_rule="legacy", **kw)  # cap_rule is recorded, cap_fixed is not
    assert p["cap_rule"] == "legacy" and "cap_fixed" not in p
    assert _case_digest(st, tmp_path, **kw) != want                     # the default rule: fixed cap


def _run_init(monkeypatch, work, n_pert, backbone, *extra):
    """`gpAE init` end to end inside `work` on a synthetic h5ad -> (YAML, masked stdout)."""
    pytest.importorskip("anndata")
    from gpae import cli
    (work / "conf").mkdir(parents=True)
    (work / "src").mkdir()
    h5 = work / "snap.h5ad"
    _snap_h5ad(h5, n_pert)
    monkeypatch.chdir(work)
    if hasattr(cli, "_find_project_root"):       # never write into this repo's own conf/
        monkeypatch.setattr(cli, "_find_project_root", lambda: work)
    monkeypatch.setattr(sys, "path", list(sys.path))      # cmd_init may prepend the root
    monkeypatch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    monkeypatch.setattr(sys, "argv", _init_argv(h5, backbone, *extra))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli.main()
    return (work / "conf" / "experiment" / "snap.yaml").read_text(), _mask(buf.getvalue(), work)


@pytest.mark.parametrize("n_pert", [500, 501])
@pytest.mark.parametrize("backbone", ["hurdle_crps", "nb_vae"])
def test_gpae_init_legacy_recipe_output_matches_its_digest(monkeypatch, tmp_path, n_pert, backbone):
    y, out = _run_init(monkeypatch, tmp_path / "legacy_recipe", n_pert, backbone, "--recipe", "legacy")
    assert _digest(y, out) == INIT_DIGESTS[(n_pert, backbone)]
    assert _run_init(monkeypatch, tmp_path / "legacy", n_pert, backbone,
                     "--recipe", "legacy", "--cap-rule", "legacy") == (y, out)


@pytest.mark.parametrize("n_pert,legacy", [(500, 50), (501, 15)])
def test_gpae_init_fixed_100_changes_only_the_cap(monkeypatch, tmp_path, n_pert, legacy):
    y0, out0 = _run_init(monkeypatch, tmp_path / "legacy_recipe", n_pert, "hurdle_crps", "--recipe", "legacy")
    y, out = _run_init(monkeypatch, tmp_path / "fixed", n_pert, "hurdle_crps", "--recipe", "legacy",
                       "--cap-rule", "fixed", "--cap-fixed", "100")
    assert y == y0.replace(f"  cap_per_category: {legacy}\n",
                           "  # cap rule: fixed (100)\n  cap_per_category: 100\n")
    assert out == out0.replace(
        f"  cap_per_category:     {legacy}\n",
        f"  cap_per_category:     100\n"
        f"    -> cap rule: fixed (100 for every dataset; the legacy rule gives {legacy} here)\n")
