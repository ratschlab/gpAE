"""`gpAE train --mse`: the MSE-AE baseline is a gpAE entry point.

Pinned here, on a tiny CPU screen:
  * the CLI selects gpae/scripts/train_mse.py, and --mse / --unweighted are exclusive;
  * the run writes run_<run>/latent_embeddings.h5ad for exactly the cells the per-(cell type,
    perturbation) pair filter keeps, with the filter's audit trail;
  * the latent is the BEST eval-loss checkpoint's (cache/model.pt), not the last step's;
  * there is NO library-size conditioning although the config says lib_size_conditioning: true
    (the architecture has no library input, so the key is inert);
  * a fixed seed gives the same latent twice;
  * a failure exits non-zero after printing the traceback.
"""
import argparse
import subprocess

import numpy as np
import pytest

ad = pytest.importorskip("anndata")
torch = pytest.importorskip("torch")

import _tiny  # noqa: E402
from gpae import cli  # noqa: E402

STEPS = 40
OVERRIDES = ["seed=42", "train_params.eval_freq=10", "train_params.logs_freq=10", "train_params.cache_freq=20",
             "logger.wandb_config.mode=disabled"]


def _args(**kw):
    base = dict(experiment="demo", seed=None, run=None, unweighted=False, mse=False, print_config=False,
                overrides=[])
    base.update(kw)
    return argparse.Namespace(**base)


def test_mse_flag_selects_the_mse_trainer(monkeypatch):
    launched = {}
    monkeypatch.setattr(cli.subprocess, "run",
                        lambda cmd: (launched.setdefault("cmd", cmd), type("R", (), {"returncode": 0})())[1])
    monkeypatch.setattr(cli, "_user_conf_overrides", lambda: [])
    with pytest.raises(SystemExit) as e:
        cli.cmd_train(_args(mse=True, experiment="my_mse", seed=3))
    assert e.value.code == 0
    assert launched["cmd"][1].endswith("gpae/scripts/train_mse.py")
    assert launched["cmd"][2:] == ["experiment=my_mse", "seed=3"]
    assert (cli._script("train_mse.py")).is_file()


def test_mse_and_unweighted_are_exclusive(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["gpAE", "train", "--experiment", "x", "--mse", "--unweighted"])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 2 and "not allowed with argument" in capsys.readouterr().err


def test_init_points_the_mse_config_at_gpae_train_mse():
    import inspect
    src = inspect.getsource(cli)
    assert "gpAE train --mse --experiment" in src


@pytest.fixture(scope="module")
def mse_run(tmp_path_factory):
    work = tmp_path_factory.mktemp("mse")
    h5 = work / "data" / "tiny.h5ad"
    _tiny.tiny_screen(h5)
    _tiny.write_config(work / "conf", "tiny_mse", h5, "mse", unweighted_iters=STEPS)

    def run(root, *extra):
        r = subprocess.run([_tiny.PY, "-m", "gpae.cli", "train", "--mse", "--experiment", "tiny_mse", *OVERRIDES,
                            f"paths.root_dir={root}", *extra], cwd=work, env=_tiny.subprocess_env(),
                           capture_output=True, text=True, timeout=600)
        return r, root / "results" / "tiny_mse" / "run_1"
    first = run(work / "a")
    return work, h5, run, first


def test_the_run_writes_the_kept_cells_latent_and_the_filter_audit(mse_run):
    _, h5, _, (r, out) = mse_run
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    lat = ad.read_h5ad(out / "latent_embeddings.h5ad")
    assert lat.shape == (_tiny.N_KEPT, 50) and list(lat.var_names) == [f"latent_{i}" for i in range(50)]
    full = ad.read_h5ad(h5)
    kept = full.obs_names[full.obs["perturbation"] != "Psmall"]
    assert list(lat.obs_names) == list(kept)                       # per-pair filter, file order
    audit = (out / "ctpert_cell_filter.txt").read_text()
    assert "EXCL\tCTA\tPsmall\t40" in audit and "KEEP\tCTB\tP3\t90" in audit
    assert f"[mse_ae] min_cells_per_ctpert=76 (per-PAIR filter): 3 perts with >=1 valid CT, 1 fully " \
           f"excluded, 6 valid (ct,pert) pairs" in r.stdout
    assert f"[train_amp] complete at step {STEPS - 1}, " in r.stdout


def test_the_latent_is_the_best_eval_checkpoints(mse_run):
    _, h5, _, (r, out) = mse_run
    from gpae.models.mse_ae import MSEAutoEncoder
    from gpae.utils.utils import _encode_batched
    lat = ad.read_h5ad(out / "latent_embeddings.h5ad")
    X = ad.read_h5ad(h5)[lat.obs_names].X
    # weights_only=True: how train_mse.py's own load of model.pt (the torch default) reads it on torch >= 2.6
    best = torch.load(out / "cache" / "model.pt", map_location="cpu", weights_only=True)
    last = torch.load(out / "cache" / "last.pt", map_location="cpu", weights_only=True)
    assert last["step"] == STEPS - 1 and best["step"] % 10 == 0 and best["step"] <= STEPS - 1

    def enc(state):
        m = MSEAutoEncoder(input_dim=_tiny.N_GENES, latent_dim=50, hidden_units=[512, 512], beta=0.01, dropout=0.0)
        m.load_state_dict(state["model_state"])
        return _encode_batched(m, X, torch.device("cpu"))
    assert np.array_equal(lat.X, enc(best))
    if best["step"] != last["step"]:
        assert not np.array_equal(lat.X, enc(last))


def test_no_library_size_conditioning_although_the_config_names_it(mse_run):
    work, _, _, (r, out) = mse_run
    cfg = (work / "conf" / "experiment" / "tiny_mse.yaml").read_text()
    assert "  lib_size_conditioning: true\n" in cfg and 'lib_size_column: "num_rna_umi"' in cfg
    st = torch.load(out / "cache" / "model.pt", map_location="cpu", weights_only=True)["model_state"]
    assert st["encoder_net.0.weight"].shape == (512, _tiny.N_GENES)            # genes only, no library input
    assert st["decoder_net.0.0.weight"].shape == (512, 50)                      # latent only, no library input
    assert not any("lib" in k for k in st)


def test_a_fixed_seed_reproduces_the_latent(mse_run):
    work, _, run, (r, out) = mse_run
    r2, out2 = run(work / "b")
    assert r2.returncode == 0, r2.stderr[-2000:]
    a, b = ad.read_h5ad(out / "latent_embeddings.h5ad"), ad.read_h5ad(out2 / "latent_embeddings.h5ad")
    assert np.array_equal(a.X, b.X)


def test_a_failed_run_exits_non_zero(mse_run):
    work, _, run, _ = mse_run
    r, out = run(work / "c", "data.processed_file_name=missing.h5ad")
    assert r.returncode != 0
    assert "An error occurred" in r.stdout and not (out / "latent_embeddings.h5ad").exists()
