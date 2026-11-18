"""The property that lets the training pipeline skip a duplicate encode.

Under `use_all_as_train`, `train_gpae.py` aliases `val_adata = train_adata` and calls
`_encode_batched` once when the two are the same object. That is only sound because an
eval-mode, no_grad encode of the same input with unchanged weights is reproducible, and
because batching does not affect the result. Both are asserted here.
"""
import numpy as np
import torch
from scipy import sparse

from gpae.utils.utils import _encode_batched


class _Enc(torch.nn.Module):
    """Small stand-in with the pieces that could plausibly break reproducibility."""

    def __init__(self, g=40, d=6):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(g, 16), torch.nn.ReLU(),
            torch.nn.BatchNorm1d(16),          # train/eval-dependent
            torch.nn.Dropout(0.5),             # a no-op only in eval mode
            torch.nn.Linear(16, d),
        )

    def encode(self, x):
        return self.net(x)


def _model():
    torch.manual_seed(0)
    m = _Enc()
    m.train()                                   # deliberately left in train mode
    return m


def _X(n=500, g=40):
    rng = np.random.default_rng(0)
    return sparse.csr_matrix((rng.random((n, g)) < 0.3) * rng.random((n, g)))


def test_repeated_encode_of_the_same_input_is_identical():
    m, X, dev = _model(), _X(), torch.device("cpu")
    a = _encode_batched(m, X, dev)
    b = _encode_batched(m, X, dev)
    assert np.array_equal(a, b), "a second encode of the same cells must reproduce the first"


def test_encode_is_independent_of_batch_size():
    m, X, dev = _model(), _X(), torch.device("cpu")
    ref = _encode_batched(m, X, dev, batch=4096)
    for b in (7, 64, 499, 500, 501):
        got = _encode_batched(m, X, dev, batch=b)
        assert np.allclose(ref, got, atol=1e-6), f"batch={b} changed the encoding"


def test_encode_puts_the_model_in_eval_mode():
    # _encode_batched calls model.eval() itself; without that, Dropout and BatchNorm would
    # make the two passes differ and the aliasing would be unsound.
    m, X, dev = _model(), _X(), torch.device("cpu")
    assert m.training is True
    _encode_batched(m, X, dev)
    assert m.training is False


def test_dense_and_sparse_inputs_agree():
    m, dev = _model(), torch.device("cpu")
    X = _X()
    assert np.allclose(_encode_batched(m, X, dev),
                       _encode_batched(m, np.asarray(X.todense()), dev), atol=1e-6)
