"""`gpAE encode` must find the checkpoint `gpAE train` just wrote.

find_checkpoint searches the pipeline's <base>/probe_loop_<run>/stats/iter_<N>/
first, then <base>/ae_model_unweighted.pt and the single-AE layout
<base>/run_<run>/cache/model.pt. These pin the resolution order and the error
message. They need no torch and no GPU.

Run:  pytest tests/test_checkpoint_discovery.py -q
"""
import os

import pytest

from gpae.utils.checkpoints import find_checkpoint


def touch(*parts):
    p = os.path.join(*parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w").close()
    return p


def test_finds_the_pipeline_checkpoint(tmp_path):
    d = str(tmp_path)
    for i in (1, 2, 3):
        touch(d, "probe_loop_1", "stats", f"iter_{i}", "ae_model.pt")
    want = touch(d, "probe_loop_1", "stats", "iter_3", "finetuned_model.pt")

    got, who = find_checkpoint(d, 1)
    assert got == want, "the highest iteration's fine-tuned checkpoint should win"
    assert who == "gpAE train"


def test_falls_back_to_ae_model_before_the_finetune_exists(tmp_path):
    d = str(tmp_path)
    touch(d, "probe_loop_1", "stats", "iter_1", "ae_model.pt")
    want = touch(d, "probe_loop_1", "stats", "iter_2", "ae_model.pt")

    got, _ = find_checkpoint(d, 1)
    assert got == want


def test_iterations_sort_numerically_not_lexically(tmp_path):
    """iter_10 is later than iter_9; a string sort gets this backwards."""
    d = str(tmp_path)
    touch(d, "probe_loop_1", "stats", "iter_9", "ae_model.pt")
    want = touch(d, "probe_loop_1", "stats", "iter_10", "ae_model.pt")

    got, _ = find_checkpoint(d, 1)
    assert got == want


def test_pipeline_wins_over_the_single_ae_layout(tmp_path):
    d = str(tmp_path)
    want = touch(d, "probe_loop_1", "stats", "iter_1", "ae_model.pt")
    touch(d, "run_1", "cache", "model.pt")

    got, who = find_checkpoint(d, 1)
    assert got == want
    assert who == "gpAE train"


@pytest.mark.parametrize("parts,who", [
    (("ae_model_unweighted.pt",), "train_unweighted.py"),
    (("run_1", "cache", "model.pt"), "legacy single-AE trainer"),
])
def test_other_layouts_are_still_found(tmp_path, parts, who):
    d = str(tmp_path)
    want = touch(d, *parts)

    got, got_who = find_checkpoint(d, 1)
    assert got == want
    assert got_who == who


def test_explicit_path_wins_and_is_checked(tmp_path):
    d = str(tmp_path)
    touch(d, "probe_loop_1", "stats", "iter_1", "ae_model.pt")
    mine = touch(d, "mine.pt")

    got, who = find_checkpoint(d, 1, explicit=mine)
    assert got == mine
    assert "explicit" in who

    with pytest.raises(FileNotFoundError, match="does not exist"):
        find_checkpoint(d, 1, explicit=os.path.join(d, "nope.pt"))


def test_the_error_names_every_place_it_looked(tmp_path):
    """The message lists every path it tried and how to pass a checkpoint."""
    with pytest.raises(FileNotFoundError) as e:
        find_checkpoint(str(tmp_path), 1)

    msg = str(e.value)
    assert "probe_loop_1" in msg
    assert "ae_model_unweighted.pt" in msg
    assert "run_1" in msg
    assert "--checkpoint" in msg
