"""The unweighted ablation must be reachable from the CLI.

These pin three things: `gpAE train --unweighted` selects the other trainer, that
trainer ships with the package, and the comment written into generated configs names a
command that exists (`gpAE train --unweighted`, never a `python scripts/...` path, which
an installed package lacks).
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
import pytest

ad = pytest.importorskip("anndata")

from gpae import cli


def _args(**kw):
    """The attribute bag cmd_train reads, with the defaults argparse would supply."""
    base = dict(experiment="demo", seed=None, run=None, unweighted=False, overrides=[])
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.mark.parametrize("unweighted, expected", [
    (False, "train_gpae.py"),
    (True, "train_unweighted.py"),
])
def test_flag_selects_the_trainer(monkeypatch, unweighted, expected):
    launched = {}

    def fake_run(cmd):
        launched["script"] = cmd[1]
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    monkeypatch.setattr(cli, "_user_conf_overrides", lambda: [])
    with pytest.raises(SystemExit) as exc:
        cli.cmd_train(_args(unweighted=unweighted))
    assert exc.value.code == 0
    assert launched["script"].endswith(expected)


def test_the_experiment_override_still_reaches_hydra(monkeypatch):
    """--unweighted must not swallow the config selection."""
    launched = {}
    monkeypatch.setattr(cli.subprocess, "run",
                        lambda cmd: (launched.setdefault("cmd", cmd),
                                     type("R", (), {"returncode": 0})())[1])
    monkeypatch.setattr(cli, "_user_conf_overrides", lambda: [])
    with pytest.raises(SystemExit):
        cli.cmd_train(_args(unweighted=True, experiment="my_exp", seed=7))
    assert "experiment=my_exp" in launched["cmd"]
    assert "seed=7" in launched["cmd"]


def test_both_trainers_are_actually_packaged():
    """The flag is worthless if the script it points at is not shipped."""
    for name in ("train_gpae.py", "train_unweighted.py"):
        assert cli._script(name).exists(), f"{name} missing from the installed package"


def test_generated_config_names_a_runnable_command(tmp_path):
    """config.py stamps this comment into every config `gpAE init` writes."""
    from gpae.config import write_experiment_yaml
    from gpae.hyperparams import compute_dataset_stats, derive_all

    n = 400
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({"ct": ["A"] * n, "p": rng.choice(["ctrl", "g1", "g2"], size=n)},
                       index=[f"c{i}" for i in range(n)])
    src = tmp_path / "stats.h5ad"
    ad.AnnData(rng.poisson(3, size=(n, 5)).astype("float32"), obs=obs).write_h5ad(src)
    stats = compute_dataset_stats(str(src), ct_col="ct", pert_col="p", ctrl="ctrl",
                                  cell_types=["A"], min_cells=10)
    out = tmp_path / "exp.yaml"
    write_experiment_yaml(
        params=derive_all(stats, batch_size=256, budget_scale=1.0),
        experiment_name="my_exp", data_raw_path="d.h5ad", data_processed_dir=".",
        data_processed_file_name="d.h5ad", u_column="umi_rank_z", guide_column="g",
        perturbation_column="p", cell_types=["A"], cell_type_column="ct",
        control_condition="ctrl", output_path=str(out),
    )
    text = out.read_text()
    assert "gpAE train --unweighted --experiment my_exp" in text
    assert "python scripts/train_unweighted.py" not in text


def test_no_module_tells_the_user_to_run_a_bare_scripts_path():
    """Guard against the whole class: `python scripts/<x>.py` is never a valid instruction
    for an installed package, since there is no repo-root scripts/ directory."""
    root = pathlib.Path(cli.__file__).parent
    offenders = []
    for path in sorted(root.rglob("*.py")):
        if "python scripts/" in path.read_text(encoding="utf-8"):
            offenders.append(str(path.relative_to(root)))
    assert not offenders, (
        "these tell the user to run a path that does not exist in the package: "
        + ", ".join(offenders)
    )
