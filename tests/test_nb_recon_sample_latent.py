"""NB-VAE reconstruction: opt-in sampled-latent readout (``sample_latent``).

By default ``reconstruct_nb_lognorm`` decodes from the posterior MEAN ``qz.loc`` and then
samples the NB. scVI's ``posterior_predictive_sample`` draws ``z ~ q(z|x)`` and then
``x ~ p(x|z)``. ``sample_latent=True`` decodes from ``inf["z"]`` -- the draw ``VAE.inference``
makes on every call and ``VAE.sample`` decodes -- which gives scVI's readout. These pin:

* the default is bitwise the posterior-mean readout written out below as the reference, and
  the default h5ad carries no recon_readout key;
* ``sample_latent=True`` is bitwise scVI's own ``VAE.sample`` path, has the same shape, and
  differs from the default;
* the latent draw adds cross-cell spread. Asserted on the expected-count readout
  (``sample=False``), where the latent is the ONLY difference. After an NB draw and
  log-normalisation the per-gene variance is not monotone in latent noise (on a toy decoder
  it moved either way by a few percent), so it is not asserted for ``sample=True``;
* ``gpAE reconstruct --sample-latent`` -> ``reconstruct.sample_latent=true`` -> the function,
  and the hurdle-CRPS path ignores it with a note.

CPU only, untrained toy models, no GPU.

Run:  pytest tests/test_nb_recon_sample_latent.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scvi")
ad = pytest.importorskip("anndata")
sp = pytest.importorskip("scipy.sparse")
from omegaconf import OmegaConf

from gpae import cli
from gpae.models.nb_vae import NBVAE
from gpae.scripts import reconstruct as R
from gpae.utils.utils import reconstruct_nb_lognorm

N_CELLS, N_GENES, LATENT, HIDDEN = 300, 40, 5, 16


def _posterior_mean_reference(model, counts_sparse, device, batch: int = 2048,
                              sample: bool = True):
    """Reference readout: decode the posterior mean qz.loc, then draw from the NB (or take its
    mean) and log-normalise."""
    model.eval()
    recon_list = []
    with torch.no_grad():
        for s in range(0, counts_sparse.shape[0], batch):
            chunk = counts_sparse[s:s + batch]
            xb = torch.from_numpy(
                chunk.toarray().astype(np.float32) if hasattr(chunk, "toarray")
                else np.asarray(chunk, dtype=np.float32)
            ).to(device, non_blocking=True)
            bi = torch.zeros(xb.shape[0], 1, device=device, dtype=torch.long)
            inf = model.vae.inference(xb, bi)
            gen = model.vae.generative(inf["qz"].loc, inf["library"], bi)
            px = gen["px"]
            x_out = px.sample().round() if sample else px.mean   # NB draw vs expected counts
            lib = x_out.sum(dim=1, keepdim=True).clamp(min=1.0)
            recon = torch.log1p(x_out / lib * 1e4)               # -> log-norm
            recon_list.append(recon.cpu())
    return torch.cat(recon_list, dim=0).numpy()


def _counts(n=N_CELLS, g=N_GENES, seed=0):
    rng = np.random.default_rng(seed)
    rate = rng.gamma(0.5, 4.0, size=(1, g))
    return sp.csr_matrix(rng.poisson(rate, size=(n, g)).astype(np.float32))


def _nbvae(likelihood="nb", seed=0):
    torch.manual_seed(seed)
    return NBVAE(input_dim=N_GENES, latent_dim=LATENT, hidden_units=[HIDDEN],
                 dropout=0.0, likelihood=likelihood)


def _run(fn, *a, seed=1, **kw):
    torch.manual_seed(seed)
    return fn(*a, **kw)


# ---------------------------------------------------------------- the function itself

@pytest.mark.parametrize("likelihood", ["nb", "zinb"])
@pytest.mark.parametrize("sample", [True, False])
@pytest.mark.parametrize("batch", [64, 2048])
def test_default_is_bitwise_the_reference(likelihood, sample, batch):
    m, X = _nbvae(likelihood), _counts()
    ref = _run(_posterior_mean_reference, m, X, "cpu", batch=batch, sample=sample)
    got = _run(reconstruct_nb_lognorm, m, X, "cpu", batch=batch, sample=sample)
    off = _run(reconstruct_nb_lognorm, m, X, "cpu", batch=batch, sample=sample,
               sample_latent=False)
    assert ref.dtype == got.dtype and ref.shape == got.shape
    assert ref.tobytes() == got.tobytes() == off.tobytes()


def test_positional_call_used_by_train_unweighted_gives_the_reference():
    """train_unweighted.py calls reconstruct_nb_lognorm(model, counts, device)."""
    m, X = _nbvae(), _counts()
    assert (_run(_posterior_mean_reference, m, X, "cpu").tobytes()
            == _run(reconstruct_nb_lognorm, m, X, "cpu").tobytes())


@pytest.mark.parametrize("likelihood", ["nb", "zinb"])
def test_sampled_latent_is_scvis_own_posterior_predictive_path(likelihood):
    """Same seed -> bitwise VAE.sample (what posterior_predictive_sample calls per batch)."""
    from scvi import REGISTRY_KEYS
    m, X = _nbvae(likelihood), _counts()
    m.eval()
    xb = torch.from_numpy(X.toarray())
    tensors = {REGISTRY_KEYS.X_KEY: xb,
               REGISTRY_KEYS.BATCH_KEY: torch.zeros(N_CELLS, 1, dtype=torch.long),
               REGISTRY_KEYS.LABELS_KEY: torch.zeros(N_CELLS, 1)}
    lib_counts = _run(m.vae.sample, tensors, seed=3)
    lib = torch.log1p(lib_counts / lib_counts.sum(1, keepdim=True).clamp(min=1.0) * 1e4).numpy()

    ours = _run(reconstruct_nb_lognorm, m, X, "cpu", batch=N_CELLS, sample=True,
                sample_latent=True, seed=3)
    default = _run(reconstruct_nb_lognorm, m, X, "cpu", batch=N_CELLS, sample=True, seed=3)
    assert np.array_equal(ours, lib), "sample_latent=True must be scVI's readout"
    assert not np.array_equal(default, lib), "the default decodes qz.loc, not scVI's draw"


@pytest.mark.parametrize("sample", [True, False])
def test_sampled_latent_has_the_same_shape_and_differs(sample):
    m, X = _nbvae(), _counts()
    a = _run(reconstruct_nb_lognorm, m, X, "cpu", batch=64, sample=sample)
    b = _run(reconstruct_nb_lognorm, m, X, "cpu", batch=64, sample=sample, sample_latent=True)
    assert a.shape == b.shape == (N_CELLS, N_GENES)
    assert a.dtype == b.dtype
    assert np.isfinite(b).all()
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("likelihood", ["nb", "zinb"])
def test_sampled_latent_adds_cross_cell_spread(likelihood):
    """Expected-count readout isolates the latent: z-draw spread >= posterior-mean spread."""
    m, X = _nbvae(likelihood), _counts()
    v_mean, v_samp = [], []
    for seed in range(5):
        a = _run(reconstruct_nb_lognorm, m, X, "cpu", batch=64, sample=False, seed=seed)
        b = _run(reconstruct_nb_lognorm, m, X, "cpu", batch=64, sample=False,
                 sample_latent=True, seed=seed)
        v_mean.append(a.var(axis=0).mean())
        v_samp.append(b.var(axis=0).mean())
    assert np.mean(v_samp) >= np.mean(v_mean)
    assert all(s >= t for s, t in zip(v_samp, v_mean))


# ---------------------------------------------------------------- config / CLI / script

def _cli_cmd(monkeypatch, *extra):
    seen = {}

    def fake_run(cmd):
        seen["cmd"] = cmd
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    monkeypatch.setattr(cli, "_user_conf_overrides", lambda: [])
    monkeypatch.setattr(sys, "argv", ["gpAE", "reconstruct", "--experiment", "demo", *extra])
    with pytest.raises(SystemExit):
        cli.main()
    return seen["cmd"]


def test_cli_flag_becomes_the_hydra_override(monkeypatch):
    assert "reconstruct.sample_latent=true" in _cli_cmd(monkeypatch, "--sample-latent")


def test_cli_without_the_flag_passes_nothing_new(monkeypatch):
    cmd = _cli_cmd(monkeypatch)
    assert not any("sample_latent" in c for c in cmd)
    assert cmd[2:] == ["experiment=demo"]


def _composed_sample_latent(overrides):
    """What the packaged reconstruct_gex.yaml resolves reconstruct.sample_latent to."""
    from hydra import compose, initialize_config_dir
    conf = Path(R.__file__).resolve().parents[1] / "conf"
    with initialize_config_dir(config_dir=str(conf), version_base=None):
        cfg = compose("reconstruct_gex", overrides=["experiment=template", *overrides])
    return cfg.reconstruct.sample_latent


def test_packaged_config_defaults_off_and_the_override_parses_to_bool():
    assert _composed_sample_latent([]) is False
    assert _composed_sample_latent(["reconstruct.sample_latent=true"]) is True


def _toy_run(tmp_path, backbone, sample_latent, recon_strategy="sample"):
    """Minimal cfg for reconstruct.main (standalone checkpoint mode) on a toy h5ad."""
    n_ctrl, n_p = 60, 60
    X = _counts(n=n_ctrl + n_p)
    lognorm = X.copy()
    lognorm.data = np.log1p(lognorm.data)
    a = ad.AnnData(X=lognorm, layers={"counts": X})
    a.obs_names = [f"c{i}" for i in range(a.n_obs)]
    a.var_names = [f"g{i}" for i in range(a.n_vars)]
    a.obs["ct"] = "A"
    a.obs["perturbation"] = ["control"] * n_ctrl + ["p1"] * n_p
    a.write_h5ad(tmp_path / "toy.h5ad")

    if backbone == "nb_vae":
        model = _nbvae()
        model_cfg = dict(backbone="nb_vae", latent_dim=LATENT, hidden_units=[HIDDEN],
                         dropout=0.0)
        train_params = {}
    else:
        from gpae.models.ae import AutoEncoder
        q = [0.01, 0.25, 0.5, 0.75, 0.99]
        torch.manual_seed(0)
        model = AutoEncoder(input_dim=N_GENES, latent_dim=LATENT, hidden_units=[HIDDEN, HIDDEN],
                            quantiles=q, recon_strategy="sample", beta=0.01, dropout=0.0)
        model_cfg = dict(backbone="hurdle_crps", latent_dim=LATENT,
                         hidden_units=[HIDDEN, HIDDEN], beta=0.01, dropout=0.0)
        train_params = dict(quantiles=q)
    ckpt = tmp_path / "model.pt"
    torch.save({"model_state": model.state_dict()}, ckpt)

    out = tmp_path / "out"
    cfg = OmegaConf.create(dict(
        seed=42, task_name="toy", cell_type_column="ct", control_condition="control",
        cell_types_of_interest=["A"], perturbations_of_interest=None,
        use_all_as_train=True, features="all",
        data=dict(processed_dir=str(tmp_path), processed_file_name="toy.h5ad",
                  perturbation_column="perturbation"),
        probe=dict(min_cells_per_ctpert=10),
        model=model_cfg, train_params=train_params,
        reconstruct=dict(checkpoint_path=str(ckpt), stage_name="s",
                         recon_strategy=recon_strategy, batch_size=32,
                         output_dir=str(out), sample_latent=sample_latent),
    ))
    R.main(cfg)
    written = sorted(f.name for f in out.glob("*.h5ad"))
    assert len(written) == 1, written
    return ad.read_h5ad(out / written[0]), written[0]


@pytest.mark.parametrize("flag, strategy, readout", [
    (False, "sample", None),
    (True, "sample", {"latent": "sampled", "likelihood": "sampled"}),
    (True, "mean", {"latent": "sampled", "likelihood": "mean"}),
])
def test_script_passes_the_flag_and_records_the_readout(tmp_path, monkeypatch,
                                                         flag, strategy, readout):
    seen = {}
    real = R.reconstruct_nb_lognorm

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)

    monkeypatch.setattr(R, "reconstruct_nb_lognorm", spy)
    # the value the packaged config + CLI override actually produce
    flag = _composed_sample_latent(["reconstruct.sample_latent=true"] if flag else [])
    out, name = _toy_run(tmp_path, "nb_vae", flag, recon_strategy=strategy)

    assert seen["sample_latent"] is flag
    assert seen["sample"] is (strategy == "sample")
    if readout is None:
        assert "recon_readout" not in out.uns, "the default output carries no recon_readout"
        assert name == "reconstructed_toy_s.h5ad", "the default file name has no suffix"
    else:
        assert dict(out.uns["recon_readout"]) == readout
        assert name == "reconstructed_toy_s_zsample.h5ad", "must not overwrite the default"


def test_hurdle_ignores_the_flag_with_a_note(tmp_path, monkeypatch, capsys):
    seen = {}
    real = R._reconstruct_checkpoint

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)

    monkeypatch.setattr(R, "_reconstruct_checkpoint", spy)
    out, name = _toy_run(tmp_path, "hurdle_crps", True)
    assert seen["sample_latent"] is False
    assert "reconstruct.sample_latent=true ignored" in capsys.readouterr().out
    assert "recon_readout" not in out.uns
    assert name == "reconstructed_toy_s.h5ad"
