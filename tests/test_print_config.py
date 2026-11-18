"""`gpAE train --print-config`: the resolved config a training command would use, without training.

Pinned:
  * for each trainer (pipeline, --unweighted, --mse) the printout equals the trainer script's own
    `--cfg job --resolve` (Hydra's composition of the same overrides);
  * nothing is launched, and neither torch nor the data is touched.
"""
import subprocess

import pytest

yaml = pytest.importorskip("yaml")
pytest.importorskip("hydra")

import _tiny  # noqa: E402

MODES = {"pipeline": ([], "train_gpae.py"), "unweighted": (["--unweighted"], "train_unweighted.py"),
         "mse": (["--mse"], "train_mse.py")}


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    w = tmp_path_factory.mktemp("printcfg")
    h5 = w / "data" / "tiny.h5ad"
    _tiny.tiny_screen(h5)
    _tiny.write_config(w / "conf", "exp_crps", h5, "hurdle_crps", refinement=True)
    _tiny.write_config(w / "conf", "exp_mse", h5, "mse")
    return w


def _yaml(text):
    lines = text.splitlines()        # train_gpae.py prints a GPU banner on import, before Hydra's YAML
    first = next(i for i, ln in enumerate(lines) if ln.startswith("project_name:"))
    return yaml.safe_load("\n".join(lines[first:]))


def _print_config(work, flags, exp, *extra):
    return subprocess.run([_tiny.PY, "-m", "gpae.cli", "train", *flags, "--experiment", exp, "--print-config",
                           "seed=7", *extra], cwd=work, env=_tiny.subprocess_env(), capture_output=True,
                          text=True, timeout=300)


@pytest.mark.parametrize("mode", sorted(MODES))
def test_print_config_is_what_the_trainer_composes(work, mode):
    flags, script = MODES[mode]
    exp = "exp_mse" if mode == "mse" else "exp_crps"
    r = _print_config(work, flags, exp)
    assert r.returncode == 0, r.stderr[-2000:]
    hydra = subprocess.run([_tiny.PY, str(_tiny.REPO / "gpae" / "scripts" / script), f"experiment={exp}", "seed=7",
                            f"hydra.searchpath=[file://{work / 'conf'}]", "--cfg", "job", "--resolve"],
                           cwd=work, env=_tiny.subprocess_env(), capture_output=True, text=True, timeout=300)
    assert hydra.returncode == 0, hydra.stderr[-2000:]
    got, want = yaml.safe_load(r.stdout), _yaml(hydra.stdout)
    assert got == want
    assert got["seed"] == 7 and got["paths"]["root_dir"] == str(work)          # GPAE_ROOT unset: the cwd
    assert ("checkpoint" in got) == (mode == "mse")                               # train_AE vs train_pipeline
    assert ("quantile_depth" in got["train_params"]) == (mode != "mse")          # the MSE shape omits it


def test_print_config_launches_nothing_and_imports_no_torch(work):
    code = ("import sys\nfrom gpae import cli\n"
            "cli.subprocess.run = lambda *a, **k: (_ for _ in ()).throw(AssertionError('launched'))\n"
            "sys.argv = ['gpAE', 'train', '--experiment', 'exp_crps', '--print-config']\n"
            "try:\n    cli.main()\nexcept SystemExit as e:\n    assert e.code == 0, e.code\n"
            "assert 'torch' not in sys.modules and 'scanpy' not in sys.modules\nprint('OK-no-torch')\n")
    r = subprocess.run([_tiny.PY, "-c", code], cwd=work, env=_tiny.subprocess_env(), capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.rstrip().endswith("OK-no-torch"), r.stdout[-1500:] + r.stderr[-1500:]
