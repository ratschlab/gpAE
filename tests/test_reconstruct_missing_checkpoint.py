"""`gpAE reconstruct` finds the checkpoints where `gpAE train` wrote them, and a checkpoint or named stage
that resolves to no file is an error, raised before the data is loaded.

`gpAE train` writes <paths.output_dir>/probe_loop_<run>/ = results/<logger.wandb_config.name>/..., so the
search follows that, whatever task_name says. Pinned here, with no model and no data:
  * the stats directory is the first that exists of: where `gpAE train` with the same experiment and
    overrides writes it (train_gpae.py's rule, which `gpAE encode-final` uses too), then the two fallback
    locations; reconstruct.probe_loop null (the default) = probe_loop_<run>, and `gpAE reconstruct --run N`
    passes run=N;
  * in it, the named stages resolve `unweighted_init` to ae_model_unweighted.pt and every other stage to
    finetuned_model.pt; with none named, every iter_N that holds a finetuned_model.pt;
  * no stats directory, a run without checkpoints, a named stage without a checkpoint and a missing
    standalone checkpoint each raise SystemExit with a message (exit status 1) before load_and_filter_data
    is called; a checkpoint that vanishes after that check is an error too.
"""
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("scanpy")
from omegaconf import OmegaConf  # noqa: E402

from gpae import cli  # noqa: E402
from gpae.scripts import reconstruct as R  # noqa: E402


def _cfg(root, task_name="exp", wandb_name="exp", run=1, **reconstruct):
    """reconstruct_gex's keys as a run composes them: paths.output_dir = results/<logger.wandb_config.name>."""
    rc = dict(stages=[], probe_loop=None, checkpoint_path=None, stage_name="standalone")
    rc.update(reconstruct)
    return OmegaConf.create(dict(task_name=task_name, run=run, seed=42, reconstruct=rc,
                                 paths=dict(root_dir=str(root), output_dir=str(root / "results" / wandb_name))))


def _run(root, name="exp", probe_loop="probe_loop_1", iters=(1, 2, 3), unweighted=False):
    """The stats tree of a finished run under results/<name>/ (empty files stand in for checkpoints)."""
    stats = root / "results" / name / probe_loop / "stats"
    stats.mkdir(parents=True)
    for i in iters:
        (stats / f"iter_{i}").mkdir()
        (stats / f"iter_{i}" / "finetuned_model.pt").write_bytes(b"x")
    if unweighted:
        (stats / "unweighted_init").mkdir()
        (stats / "unweighted_init" / "ae_model_unweighted.pt").write_bytes(b"x")
    return stats


def _iter3(stats):
    return [(f"iter_{i}", str(stats / f"iter_{i}" / "finetuned_model.pt")) for i in (1, 2, 3)]


@pytest.fixture
def no_data(monkeypatch):
    def refuse(cfg):
        raise AssertionError("the data was loaded before the checkpoints were checked")
    monkeypatch.setattr(R, "_load_and_filter_data", refuse)


# ---------------------------------------------------------------------------
# where the run is
# ---------------------------------------------------------------------------

def test_the_candidates_start_where_gpae_train_writes(tmp_path):
    r = tmp_path / "results"
    assert R._stats_dirs(_cfg(tmp_path, task_name="retrain", wandb_name="exp", run=2)) == [
        str(r / "exp" / "probe_loop_2" / "stats"),                  # train_gpae.py: <output_dir>/probe_loop_<run>
        str(r / "retrain" / "probe_loop_2" / "stats"),              # fallback: results/<task_name>
        str(r / "exp" / "run_2" / "probe_loop_2" / "stats")]        # ... and <output_dir>/run_<run>
    assert R._stats_dirs(_cfg(tmp_path)) == [str(r / "exp" / "probe_loop_1" / "stats"),
                                             str(r / "exp" / "run_1" / "probe_loop_1" / "stats")]
    assert R._stats_dirs(_cfg(tmp_path, probe_loop="probe_loop_7"))[0] == str(r / "exp" / "probe_loop_7" / "stats")


def test_a_task_name_override_finds_the_run_gpae_train_wrote(tmp_path, capsys):
    """A run trained with task_name=<another name> still lands in results/<W&B name>/."""
    stats = _run(tmp_path, name="exp")
    assert R._stage_checkpoints(_cfg(tmp_path, task_name="retrain_crps")) == _iter3(stats)
    assert f"[reconstruct] stats dir: {stats}" in capsys.readouterr().out


def test_run_n_reads_probe_loop_n(tmp_path):
    _run(tmp_path, probe_loop="probe_loop_1", iters=(1,))
    stats2 = _run(tmp_path, probe_loop="probe_loop_2")
    assert R._stage_checkpoints(_cfg(tmp_path, run=2)) == _iter3(stats2)
    assert R._stage_checkpoints(_cfg(tmp_path, run=2, probe_loop="probe_loop_1"))[0][0] == "iter_1"


def test_the_task_name_location_is_a_fallback(tmp_path):
    stats = _run(tmp_path, name="retrain")              # nothing under results/<W&B name>
    assert R._stage_checkpoints(_cfg(tmp_path, task_name="retrain", wandb_name="exp")) == _iter3(stats)


def test_where_gpae_train_writes_wins_over_the_fallback(tmp_path):
    _run(tmp_path, name="retrain", iters=(1,))
    stats = _run(tmp_path, name="exp")
    assert R._stage_checkpoints(_cfg(tmp_path, task_name="retrain", wandb_name="exp")) == _iter3(stats)


def test_no_stats_directory_exits_non_zero_and_says_where_it_looked(tmp_path, no_data):
    with pytest.raises(SystemExit) as e:
        R.main(_cfg(tmp_path, task_name="retrain", run=2))
    assert isinstance(e.value.code, str)                        # a message: exit status 1
    assert "no stats directory of this run" in e.value.code
    assert str(tmp_path / "results" / "exp" / "probe_loop_2" / "stats") in e.value.code


def test_the_cli_passes_run(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd: seen.setdefault("cmd", cmd) and type("R", (), {"returncode": 0})())
    monkeypatch.setattr(cli, "_user_conf_overrides", lambda: [])
    monkeypatch.setattr(sys, "argv", ["gpAE", "reconstruct", "--experiment", "demo", "--run", "2"])
    with pytest.raises(SystemExit):
        cli.main()
    assert seen["cmd"][2:] == ["experiment=demo", "run=2"]


# ---------------------------------------------------------------------------
# the stages in it
# ---------------------------------------------------------------------------

def test_stages_resolve_to_their_checkpoints(tmp_path):
    stats = _run(tmp_path, unweighted=True)
    (stats / "iter_backup").mkdir()                     # not an iter_<N>: ignored, not a crash
    assert R._stage_checkpoints(_cfg(tmp_path)) == _iter3(stats)
    assert R._stage_checkpoints(_cfg(tmp_path, stages=["unweighted_init", "iter_3"])) == [
        ("unweighted_init", str(stats / "unweighted_init" / "ae_model_unweighted.pt")),
        ("iter_3", str(stats / "iter_3" / "finetuned_model.pt"))]
    ckpt = stats / "iter_2" / "finetuned_model.pt"
    assert R._stage_checkpoints(_cfg(tmp_path, checkpoint_path=str(ckpt), stage_name="mine")) == [
        ("mine", str(ckpt))]


@pytest.mark.parametrize("stages,missing", [(["iter_4"], ["iter_4"]), (["iter_1", "iter_4"], ["iter_4"]),
                                            (["unweighted_init", "iter_2"], ["unweighted_init"])])
def test_a_named_stage_without_a_checkpoint_exits_non_zero(tmp_path, no_data, stages, missing):
    _run(tmp_path)
    with pytest.raises(SystemExit) as e:
        R.main(_cfg(tmp_path, stages=stages))
    assert isinstance(e.value.code, str)                        # a message: exit status 1
    assert f"no checkpoint for stage(s) {missing}" in e.value.code
    assert "Stages present in this run: ['iter_1', 'iter_2', 'iter_3']" in e.value.code


def test_a_missing_standalone_checkpoint_exits_non_zero(tmp_path, no_data):
    with pytest.raises(SystemExit) as e:
        R.main(_cfg(tmp_path, checkpoint_path=str(tmp_path / "nope.pt")))
    assert isinstance(e.value.code, str) and e.value.code.endswith(f"checkpoint not found: {tmp_path / 'nope.pt'}")


def test_a_run_without_checkpoints_exits_non_zero(tmp_path, no_data):
    _run(tmp_path, iters=())
    with pytest.raises(SystemExit) as e:
        R.main(_cfg(tmp_path))
    assert isinstance(e.value.code, str) and "nothing to do" in e.value.code


def test_a_checkpoint_that_vanished_after_the_check_is_an_error_too(tmp_path):
    with pytest.raises(SystemExit, match="checkpoint not found"):
        R._reconstruct_checkpoint(None, str(tmp_path / "gone.pt"), None, "cpu", "sample", 32,
                                  str(tmp_path), "exp", "iter_3")
