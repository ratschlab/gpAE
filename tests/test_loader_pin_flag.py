"""The pinning flag must change allocation only -- never values.

`GPAE_PIN_HOST_MEMORY=0` stops the loader from page-locking its host copy of the data, which
lowers the host memory a run needs. That is only acceptable if the batches a run sees are
bit-identical, which is what these tests assert.

Every test here is about pinning, so the module needs a host that can pin (tests/conftest.py skips
it elsewhere; test_env_parsing's clean-up also re-imports the loader with the pinned default).
"""
import numpy as np
import pytest
import torch
from scipy import sparse

from gpae.utils import loaders
from gpae.utils.loaders import AELoader

pytestmark = pytest.mark.pins_host_memory


def _adata(n=400, g=30):
    import anndata as ad
    import pandas as pd
    rng = np.random.default_rng(0)
    X = sparse.csr_matrix((rng.random((n, g)) < 0.4) * rng.random((n, g)))
    obs = pd.DataFrame({"cell_type": rng.choice(["A", "B"], n),
                        "perturbation": rng.choice(["p1", "p2", "ctrl"], n)},
                       index=[f"c{i}" for i in range(n)])
    return ad.AnnData(X=X, obs=obs)


def _batches(pin, seed=7, steps=5, log_lib=None):
    a = _adata()
    ld = AELoader(a, batch_size=16, ct_key="cell_type", pert_key="perturbation",
                  base_sampling="proportion", log_lib=log_lib, pin=pin)
    np.random.seed(seed)
    out = []
    for _ in range(steps):
        xb, lb = ld.step()
        out.append((xb.clone(), None if lb is None else lb.clone()))
    return ld, out


def test_pinned_and_unpinned_yield_identical_batches():
    _, a = _batches(True)
    _, b = _batches(False)
    for (xa, _), (xb, _) in zip(a, b):
        assert torch.equal(xa, xb), "unpinning changed the batch values"


def test_flag_actually_controls_pinning():
    la, _ = _batches(True)
    lb, _ = _batches(False)
    assert la._X.is_pinned() is True
    assert lb._X.is_pinned() is False


def test_log_lib_path_also_identical_and_unpinned():
    ll = np.arange(400, dtype=np.float32)
    la, a = _batches(True, log_lib=ll)
    lb, b = _batches(False, log_lib=ll)
    assert la._log_lib.is_pinned() and not lb._log_lib.is_pinned()
    for (_, ma), (_, mb) in zip(a, b):
        assert torch.equal(ma, mb), "unpinning changed log_lib values"


def test_the_default_is_pinned():
    assert loaders._PIN_DEFAULT is True, "the loader pins by default"
    a = _adata()
    ld = AELoader(a, batch_size=16, ct_key="cell_type", pert_key="perturbation")
    assert ld._X.is_pinned() is True


@pytest.mark.parametrize("val,expected", [("0", False), ("false", False), ("1", True), ("", True)])
def test_env_parsing(val, expected, monkeypatch):
    monkeypatch.setenv("GPAE_PIN_HOST_MEMORY", val)
    import importlib
    importlib.reload(loaders)
    assert loaders._PIN_DEFAULT is expected
    monkeypatch.delenv("GPAE_PIN_HOST_MEMORY")
    importlib.reload(loaders)
