"""How `gpAE init` decides use_all_as_train for a user-supplied train/test split.

Pinned here: an explicit --use-all-as-train true / false wins. Otherwise the default recipe
trains on every cell and says so when that overrides a split, and any other recipe (legacy)
keeps a train_split that has cells other than 'train' (use_all_as_train: false). The decision
lands in the generated config. The pipeline's own handling of the split (held-out cells excluded
from gene weights, AE training and the probe, and encoded at the end with a NaN posterior) needs
a real training run and is not covered here.
"""
import types

import numpy as np
import pandas as pd
import pytest

ad = pytest.importorskip("anndata")

from gpae.cli import _resolve_use_all_as_train


def _h5ad(tmp_path, split=None, name="d.h5ad"):
    n = 40
    a = ad.AnnData(np.random.default_rng(0).poisson(3, size=(n, 5)).astype("float32"),
                   obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]))
    if split is not None:
        a.obs["train_split"] = split
    p = tmp_path / name
    a.write_h5ad(p)
    return str(p)


def _args(h5ad, use_all="auto", recipe=None):
    return types.SimpleNamespace(h5ad=h5ad, use_all_as_train=use_all, recipe=recipe)


def test_a_train_test_split_is_respected(tmp_path):
    split = ["train"] * 28 + ["test"] * 12
    assert _resolve_use_all_as_train(_args(_h5ad(tmp_path, split))) is False


def test_a_train_val_split_is_respected_too(tmp_path):
    split = ["train"] * 30 + ["val"] * 10
    assert _resolve_use_all_as_train(_args(_h5ad(tmp_path, split))) is False


def test_no_split_column_means_train_on_everything(tmp_path):
    assert _resolve_use_all_as_train(_args(_h5ad(tmp_path))) is True


def test_an_all_train_column_is_not_a_split(tmp_path):
    """Nothing is being held out, so there is nothing to protect."""
    assert _resolve_use_all_as_train(_args(_h5ad(tmp_path, ["train"] * 40))) is True


@pytest.mark.parametrize("flag,expect", [("true", True), ("false", False)])
def test_the_flag_overrides_detection(tmp_path, flag, expect):
    split = ["train"] * 28 + ["test"] * 12
    assert _resolve_use_all_as_train(_args(_h5ad(tmp_path, split), flag)) is expect


def test_an_unreadable_h5ad_falls_back_rather_than_crashing(tmp_path):
    assert _resolve_use_all_as_train(_args(str(tmp_path / "nope.h5ad"))) is True


def test_the_generated_config_says_what_was_decided(tmp_path):
    """The YAML is what the pipeline reads, so the decision has to land there."""
    from gpae.config import write_experiment_yaml
    from gpae.hyperparams import compute_dataset_stats, derive_all

    # Build params the way `gpAE init` does, rather than hand-listing the keys the
    # writer happens to need today.
    n = 400
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({
        "ct": ["A"] * n,
        "p": rng.choice(["ctrl", "g1", "g2"], size=n),
    }, index=[f"c{i}" for i in range(n)])
    a = ad.AnnData(rng.poisson(3, size=(n, 5)).astype("float32"), obs=obs)
    src = tmp_path / "stats.h5ad"
    a.write_h5ad(src)
    stats = compute_dataset_stats(str(src), ct_col="ct", pert_col="p", ctrl="ctrl",
                                  cell_types=["A"], min_cells=10)
    common = dict(
        params=derive_all(stats, batch_size=256, budget_scale=1.0),
        experiment_name="t", data_raw_path="d.h5ad", data_processed_dir=".",
        data_processed_file_name="d.h5ad", u_column="umi_rank_z", guide_column="g",
        perturbation_column="p", cell_types=["A"], cell_type_column="ct",
        control_condition="ctrl",
    )
    for use_all, expected in ((True, "use_all_as_train: true"),
                              (False, "use_all_as_train: false")):
        out = tmp_path / f"{use_all}.yaml"
        write_experiment_yaml(output_path=str(out), use_all_as_train=use_all, **common)
        assert expected in out.read_text()


# ---------------------------------------------------------------------------
# --recipe default implies use_all_as_train (every cell of the data file trains)
# ---------------------------------------------------------------------------

def test_the_default_recipe_trains_on_every_cell_even_with_a_split(tmp_path, capsys):
    split = ["train"] * 28 + ["test"] * 12
    assert _resolve_use_all_as_train(_args(_h5ad(tmp_path, split), recipe="default")) is True
    assert "12 cells that are not 'train' WILL be trained on" in capsys.readouterr().out


def test_the_default_recipe_is_silent_without_a_split(tmp_path, capsys):
    assert _resolve_use_all_as_train(_args(_h5ad(tmp_path), recipe="default")) is True
    assert "WILL be trained on" not in capsys.readouterr().out


def test_the_legacy_recipe_respects_a_split(tmp_path):
    split = ["train"] * 28 + ["test"] * 12
    assert _resolve_use_all_as_train(_args(_h5ad(tmp_path, split), recipe="legacy")) is False


@pytest.mark.parametrize("flag,expect", [("true", True), ("false", False)])
def test_an_explicit_flag_wins_over_the_default_recipe(tmp_path, flag, expect):
    split = ["train"] * 28 + ["test"] * 12
    assert _resolve_use_all_as_train(_args(_h5ad(tmp_path, split), flag, recipe="default")) is expect


def _cli_init(monkeypatch, work, split, *extra):
    """Run `gpAE init` itself on a small synthetic screen whose obs carries a train_split."""
    import contextlib
    import io
    import sys
    from omegaconf import OmegaConf
    from gpae import cli
    (work / "conf").mkdir(parents=True)
    (work / "src").mkdir()
    ct, pert = [], []
    for c in ("CT0", "CT1"):
        for k in range(30):
            ct += [c] * 80
            pert += [f"g{k:03d}"] * 80
        ct += [c] * 200
        pert += ["ctrl"] * 200
    obs = pd.DataFrame({"ct": ct, "p": pert}, index=[f"c{i}" for i in range(len(ct))])
    if split:
        obs["train_split"] = np.where(np.arange(len(ct)) % 10 < 7, "train", "test")
    h5 = work / "syn.h5ad"
    ad.AnnData(np.zeros((len(ct), 5), dtype="float32"), obs=obs).write_h5ad(h5)
    monkeypatch.chdir(work)
    if hasattr(cli, "_find_project_root"):            # never write into this repo's own conf/
        monkeypatch.setattr(cli, "_find_project_root", lambda: work)
    monkeypatch.setattr(sys, "argv", ["gpAE", "init", "--h5ad", str(h5), "--cell-type-column", "ct",
                                      "--perturbation-column", "p", "--control-condition", "ctrl",
                                      "--cell-types", "CT0", "CT1", "--name", "rec", "--data-raw-path", "d.h5ad",
                                      "--data-processed-dir", ".", "--data-processed-file-name", "d.h5ad",
                                      "--min-cells", "25", *extra])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli.main()
    cfg = OmegaConf.to_container(OmegaConf.load(work / "conf" / "experiment" / "rec.yaml"))
    return cfg, buf.getvalue()


@pytest.mark.parametrize("extra,expect", [((), True),                         # the default recipe
                                          (("--recipe", "default"), True),
                                          (("--recipe", "legacy"), False),
                                          (("--use-all-as-train", "false"), False)])
def test_gpae_init_writes_the_recipes_use_all_as_train(monkeypatch, tmp_path, extra, expect):
    pytest.importorskip("omegaconf")
    cfg, out = _cli_init(monkeypatch, tmp_path / "w", True, *extra)
    assert cfg["use_all_as_train"] is expect, out

