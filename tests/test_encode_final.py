"""`gpAE encode-final`: encode the final model of a run with the optional refinement.

A run with N >= 2 outer iterations encodes the start of each iteration (all_iterN is the model after
continuation N-1) and never encodes its final model, iter_N/finetuned_model.pt. `gpAE encode-final`
encodes it, after re-encoding the previous model and checking that it reproduces the stored latent
exactly (the anchor).

Pinned here:
  * file discovery: anchor = iter_{N-1}/finetuned_model.pt against iter_N/<stem>__all_iterN.h5ad,
    final = iter_N/finetuned_model.pt, outputs next to the stored latent; a one-iteration run is
    refused;
  * the CLI's default run directory is the one training writes (results/<logger.wandb_config.name>,
    which need not be <task_name>);
  * end to end on a tiny 3-iteration run, both backbones, on the CPU: the anchor holds with
    max |dZ| = 0, the final latent is the encode of iter_3's model, outputs are never overwritten,
    the CPU needs an explicit opt-in, and a failed anchor writes no final latent.
"""
import json
import subprocess

import numpy as np
import pytest

ad = pytest.importorskip("anndata")
torch = pytest.importorskip("torch")

import _tiny  # noqa: E402
from gpae import cli  # noqa: E402

BACKBONES = ("hurdle_crps", "nb_vae")


# ---------------------------------------------------------------------------
# 1. file discovery and the CLI's invocation (no training)
# ---------------------------------------------------------------------------

def _fake_run(stats, n=3, stem="encoded_cells_exp", latents=1):
    for i in range(1, n + 1):
        (stats / f"iter_{i}").mkdir(parents=True, exist_ok=True)
        (stats / f"iter_{i}" / "finetuned_model.pt").write_bytes(b"x")
        for k in range(latents):
            (stats / f"iter_{i}" / f"{stem}{'_dup' * k}__all_iter{i}.h5ad").write_bytes(b"x")
    return stats


def test_files_of_a_three_iteration_run(tmp_path):
    s = _fake_run(tmp_path / "stats")
    f = cli._final_model_files(s)
    assert f["iteration"] == 3
    assert f["anchor_ckpt"] == s / "iter_2" / "finetuned_model.pt"
    assert f["anchor_latent"] == s / "iter_3" / "encoded_cells_exp__all_iter3.h5ad"
    assert f["new_ckpt"] == s / "iter_3" / "finetuned_model.pt"
    assert f["out"] == s / "iter_3" / "encoded_cells_exp__final_model.h5ad"              # the output names
    assert f["anchor_out"] == s / "iter_3" / "encoded_cells_exp__after_cont2_reencode.h5ad"
    g = cli._final_model_files(s, iteration=2)
    assert (g["anchor_ckpt"], g["new_ckpt"]) == (s / "iter_1" / "finetuned_model.pt", s / "iter_2" / "finetuned_model.pt")


@pytest.mark.parametrize("make,msg", [
    (lambda s: _fake_run(s, n=1), "a one-iteration run has no un-encoded final model"),
    (lambda s: _fake_run(s, latents=2), "expected exactly one *__all_iter3.h5ad"),
    (lambda s: s.mkdir(parents=True), "no iter_*/finetuned_model.pt"),
    (lambda s: (_fake_run(s), (s / "iter_2" / "finetuned_model.pt").unlink()), "input missing"),
])
def test_files_refusals(tmp_path, make, msg):
    s = tmp_path / "stats"
    make(s)
    with pytest.raises(SystemExit, match=None) as e:
        cli._final_model_files(s)
    assert msg in str(e.value)


def test_cli_passes_the_user_and_enc_overrides(monkeypatch, tmp_path):
    s = _fake_run(tmp_path / "stats")
    seen = {}

    def fake_run(cmd, env=None):
        seen.update(cmd=cmd, env=env)
        return type("R", (), {"returncode": 0})()
    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    monkeypatch.setattr(cli, "_user_conf_overrides", lambda: ["hydra.searchpath=[file:///c]"])
    monkeypatch.setattr("sys.argv", ["gpAE", "encode-final", "--experiment", "exp", "--stats-dir", str(s),
                                     "--allow-cpu", "--anchor-tol", "1e-6", "task_name=t"])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 0
    cmd = seen["cmd"]
    assert cmd[1].endswith("gpae/scripts/encode_final.py")
    assert cmd[2:] == ["experiment=exp", "hydra.searchpath=[file:///c]", "task_name=t",
                       f"+enc.anchor_ckpt={s}/iter_2/finetuned_model.pt",
                       f"+enc.anchor_latent={s}/iter_3/encoded_cells_exp__all_iter3.h5ad",
                       f"+enc.new_ckpt={s}/iter_3/finetuned_model.pt",
                       f"+enc.out_h5ad={s}/iter_3/encoded_cells_exp__final_model.h5ad",
                       f"+enc.anchor_out_h5ad={s}/iter_3/encoded_cells_exp__after_cont2_reencode.h5ad",
                       "+enc.iteration=3", "+enc.allow_cpu=true"]
    assert seen["env"]["ENC_ANCHOR_TOL"] == "1e-06"


def test_the_default_run_dir_follows_the_wandb_name_not_the_task_name(monkeypatch, tmp_path):
    h5 = tmp_path / "data" / "tiny.h5ad"
    _tiny.tiny_screen(h5)
    _tiny.write_config(tmp_path / "conf", "exp", h5, "hurdle_crps", refinement=True)
    s = _fake_run(tmp_path / "root" / "results" / "wb_name" / "probe_loop_1" / "stats")
    seen = {}
    monkeypatch.setattr(cli.subprocess, "run",
                        lambda cmd, env=None: (seen.setdefault("cmd", cmd), type("R", (), {"returncode": 0})())[1])
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GPAE_ROOT", raising=False)
    monkeypatch.setattr("sys.argv", ["gpAE", "encode-final", "--experiment", "exp", f"paths.root_dir={tmp_path / 'root'}",
                                     "task_name=other_task", "logger.wandb_config.name=wb_name"])
    with pytest.raises(SystemExit):
        cli.main()
    assert f"+enc.new_ckpt={s}/iter_3/finetuned_model.pt" in seen["cmd"]


# ---------------------------------------------------------------------------
# 2. end to end on a tiny 3-iteration pipeline run (CPU)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """One pipeline run with the optional refinement per backbone (max_outer_iters 3, init 20 + 3 x
    cont 20 steps)."""
    work = tmp_path_factory.mktemp("encf")
    h5 = work / "data" / "tiny.h5ad"
    _tiny.tiny_screen(h5)
    out = {}
    for bb in BACKBONES:
        _tiny.write_config(work / "conf", f"tiny_{bb}", h5, bb, refinement=True, init_ae_iters=20,
                           cont_ae_iters=20, unweighted_iters=80)
        r = subprocess.run([_tiny.PY, "-m", "gpae.cli", "train", "--experiment", f"tiny_{bb}", "probe.clf_iters=50",
                            "logger.wandb_config.mode=disabled", f"paths.root_dir={work / 'root'}"],
                           cwd=work, env=_tiny.subprocess_env(), capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        out[bb] = work / "root" / "results" / f"tiny_{bb}" / "probe_loop_1" / "stats"
        assert (out[bb] / "iter_3" / "finetuned_model.pt").is_file()
    return work, h5, out


def _encode_final(work, bb, *extra, env=None):
    return subprocess.run([_tiny.PY, "-m", "gpae.cli", "encode-final", "--experiment", f"tiny_{bb}", *extra,
                           f"paths.root_dir={work / 'root'}"], cwd=work, env=env or _tiny.subprocess_env(),
                          capture_output=True, text=True, timeout=900)


@pytest.mark.parametrize("bb", BACKBONES)
def test_the_anchor_holds_bitwise_and_the_final_model_is_encoded(runs, bb):
    work, h5, stats = runs
    r = _encode_final(work, bb, "--allow-cpu")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    it = stats[bb] / "iter_3"
    stored = ad.read_h5ad(it / f"encoded_cells_tiny_{bb}__all_iter3.h5ad")
    anchor = ad.read_h5ad(it / f"encoded_cells_tiny_{bb}__after_cont2_reencode.h5ad")
    final = ad.read_h5ad(it / f"encoded_cells_tiny_{bb}__final_model.h5ad")
    rec = json.loads((it / f"encoded_cells_tiny_{bb}__final_model_encode_anchor.json").read_text())
    assert rec["anchor_pass"] is True and rec["anchor_tolerance"] == 0.0
    assert rec["anchor_iter2_finetuned"]["max_abs_diff_vs_all_iter3"] == 0.0
    assert np.array_equal(anchor.X, stored.X)                                     # bitwise
    assert final.obs.equals(stored.obs) and list(final.var_names) == list(stored.var_names)
    assert not np.array_equal(final.X, stored.X)                                  # continuation 3 moved it
    # independently: the final latent IS iter_3/finetuned_model.pt encoded on the run's cohort
    from omegaconf import OmegaConf
    from gpae.utils.loading import load_and_filter_data, load_model
    from gpae.utils.utils import _encode_batched
    cfg = OmegaConf.load(work / "conf" / "experiment" / f"tiny_{bb}.yaml")
    data = load_and_filter_data(cfg)
    model, _ = load_model(it / "finetuned_model.pt", cfg, n_genes=data.n_vars)
    src = data.layers["counts"] if bb == "nb_vae" else data.X
    z = _encode_batched(model, src, torch.device("cpu"))[data.obs_names.get_indexer(final.obs_names)]
    assert np.array_equal(z, final.X)
    assert final.uns["lean_note"] == f"encode of {it / 'finetuned_model.pt'} (after continuation 3 = the final model)"


def test_it_never_overwrites_and_needs_an_explicit_cpu_opt_in(runs):
    work, _, stats = runs
    r = _encode_final(work, "hurdle_crps")                                        # no --allow-cpu
    assert r.returncode != 0 and "no CUDA device" in r.stdout + r.stderr
    r = _encode_final(work, "hurdle_crps", "--allow-cpu", "--out", str(work / "fresh.h5ad"),
                      "--anchor-out", str(work / "fresh_anchor.h5ad"))
    assert r.returncode == 0, r.stderr[-2000:]
    r = _encode_final(work, "hurdle_crps", "--allow-cpu", "--out", str(work / "fresh.h5ad"),
                      "--anchor-out", str(work / "other_anchor.h5ad"))
    assert r.returncode != 0 and "refusing to overwrite" in r.stdout + r.stderr


def test_a_failed_anchor_writes_no_final_latent(runs, tmp_path):
    work, _, stats = runs
    it = stats["hurdle_crps"] / "iter_3"
    bad = ad.read_h5ad(it / "encoded_cells_tiny_hurdle_crps__all_iter3.h5ad")
    bad.X = bad.X.copy()
    bad.X[0, 0] += np.float32(1e-3)
    bad_path = tmp_path / "tampered__all_iter3.h5ad"
    bad.write_h5ad(bad_path)
    out, aout = tmp_path / "final.h5ad", tmp_path / "anchor.h5ad"
    r = subprocess.run([_tiny.PY, str(cli._script("encode_final.py")), "experiment=tiny_hurdle_crps",
                        f"hydra.searchpath=[file://{work / 'conf'}]", f"paths.root_dir={work / 'root'}",
                        f"+enc.anchor_ckpt={stats['hurdle_crps'] / 'iter_2' / 'finetuned_model.pt'}",
                        f"+enc.anchor_latent={bad_path}", f"+enc.new_ckpt={it / 'finetuned_model.pt'}",
                        f"+enc.out_h5ad={out}", f"+enc.anchor_out_h5ad={aout}", "+enc.allow_cpu=true"],
                       cwd=work, env=_tiny.subprocess_env(), capture_output=True, text=True, timeout=900)
    assert r.returncode == 3 and "ANCHOR FAILED" in r.stdout
    assert aout.exists() and not out.exists()
    rec = json.loads((tmp_path / "final_encode_anchor.json").read_text())
    assert rec["anchor_pass"] is False and "final_iter3_finetuned" not in rec
