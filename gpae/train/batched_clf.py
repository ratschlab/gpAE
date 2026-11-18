"""GPU-batched classifier training for the PU-learning probe.

Replaces the per-pair joblib CPU parallelism with a single GPU kernel that
trains all ~560 classifiers simultaneously via torch.bmm.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from gpae.train.ae import _make_folds


# ---------------------------------------------------------------------------
# BatchedClassifiers
# ---------------------------------------------------------------------------

class BatchedClassifiers:
    """N classifiers stacked into batched weight tensors.

    Architecture per classifier: input_dim → hidden_dim (ReLU, dropout) → 1.
    Forward uses torch.bmm so all N classifiers run in one kernel.
    """

    def __init__(self, N: int, input_dim: int, hidden_dim: int,
                 dropout: float, device: torch.device):
        self.N = N
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.device = device

        self.W1 = torch.empty(N, input_dim, hidden_dim, device=device)
        self.b1 = torch.zeros(N, 1, hidden_dim, device=device)
        self.W2 = torch.empty(N, hidden_dim, 1, device=device)
        self.b2 = torch.zeros(N, 1, 1, device=device)

        self._kaiming_init(torch.ones(N, dtype=torch.bool, device=device))

        for t in [self.W1, self.b1, self.W2, self.b2]:
            t.requires_grad_(True)

    def _kaiming_init(self, mask: torch.Tensor):
        """Kaiming-uniform init for pairs indicated by *mask*."""
        idx = mask.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return
        n = idx.numel()
        fan_in1 = self.input_dim
        std1 = math.sqrt(2.0 / fan_in1)
        self.W1.data[idx] = torch.randn(n, self.input_dim, self.hidden_dim,
                                        device=self.device) * std1
        self.b1.data[idx] = 0.0

        fan_in2 = self.hidden_dim
        std2 = math.sqrt(2.0 / fan_in2)
        self.W2.data[idx] = torch.randn(n, self.hidden_dim, 1,
                                        device=self.device) * std2
        self.b2.data[idx] = 0.0

    def reinitialize(self, mask: torch.Tensor):
        """Re-init weights for selected pairs (used between pi levels)."""
        with torch.no_grad():
            self._kaiming_init(mask)

    def parameters(self) -> List[torch.Tensor]:
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, Z: torch.Tensor, active_mask: torch.Tensor,
                training: bool = True) -> torch.Tensor:
        """
        Z:           (N, B, input_dim)
        active_mask: (N,) bool
        Returns:     (N, B) logits  (inactive pairs get zeros)
        """
        idx = active_mask.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return torch.zeros(Z.shape[0], Z.shape[1], device=self.device)

        Za = Z[idx]                                     # (A, B, D)
        h = torch.bmm(Za, self.W1[idx]) + self.b1[idx]  # (A, B, H)
        h = F.relu(h)
        if training and self.dropout > 0:
            h = F.dropout(h, p=self.dropout, training=True)
        logits_a = torch.bmm(h, self.W2[idx]) + self.b2[idx]  # (A, B, 1)
        logits_a = logits_a.squeeze(-1)                        # (A, B)

        out = torch.zeros(Z.shape[0], Z.shape[1], device=self.device)
        out[idx] = logits_a
        return out

    def save_subset(self, mask: torch.Tensor,
                    dest: Dict[str, torch.Tensor]):
        """Copy weight slices for *mask* pairs into *dest* tensors."""
        with torch.no_grad():
            for name, src in zip(["W1", "b1", "W2", "b2"],
                                 [self.W1, self.b1, self.W2, self.b2]):
                dest[name][mask] = src[mask].clone()

    def load_from_saved(self, saved: Dict[str, torch.Tensor]):
        """Load all weights from saved dict."""
        with torch.no_grad():
            self.W1.data.copy_(saved["W1"])
            self.b1.data.copy_(saved["b1"])
            self.W2.data.copy_(saved["W2"])
            self.b2.data.copy_(saved["b2"])


# ---------------------------------------------------------------------------
# BatchedData
# ---------------------------------------------------------------------------

@dataclass
class BatchedData:
    """Pre-padded data for N pairs on GPU."""
    Z: torch.Tensor        # (N, C_max, D)
    u: torch.Tensor        # (N, C_max, 1)
    is_pos: torch.Tensor   # (N, C_max) bool
    lengths: torch.Tensor  # (N,) int
    mask: torch.Tensor     # (N, C_max) bool


def build_batched_data(
    pair_data: List[Optional[dict]],
    latent_dim: int,
    device: torch.device,
) -> Tuple[BatchedData, torch.Tensor]:
    """Pack variable-length per-pair arrays into padded GPU tensors.

    Returns (BatchedData, valid_pairs_mask) where valid_pairs_mask is (N,)
    bool indicating which pairs have data (non-None).
    """
    N = len(pair_data)
    valid = torch.zeros(N, dtype=torch.bool, device=device)
    raw_lengths = []
    for i, pd in enumerate(pair_data):
        if pd is not None:
            raw_lengths.append(len(pd["Z_local"]))
            valid[i] = True
        else:
            raw_lengths.append(0)

    C_max = max(raw_lengths) if raw_lengths else 1

    Z = torch.zeros(N, C_max, latent_dim, device=device)
    u = torch.zeros(N, C_max, 1, device=device)
    is_pos = torch.zeros(N, C_max, dtype=torch.bool, device=device)
    lengths = torch.zeros(N, dtype=torch.long, device=device)
    mask = torch.zeros(N, C_max, dtype=torch.bool, device=device)

    for i, pd in enumerate(pair_data):
        if pd is None:
            continue
        n_i = len(pd["Z_local"])
        Z[i, :n_i] = torch.from_numpy(pd["Z_local"]).float()
        u[i, :n_i, 0] = torch.from_numpy(pd["u_local"]).float()
        is_pos[i, :n_i] = torch.from_numpy(pd["pos_local"].astype(np.uint8)).bool()
        lengths[i] = n_i
        mask[i, :n_i] = True

    return BatchedData(Z=Z, u=u, is_pos=is_pos, lengths=lengths, mask=mask), valid


def _repack_subset(full: BatchedData, indices_per_pair: List[Optional[np.ndarray]],
                   device: torch.device) -> BatchedData:
    """Build a new BatchedData containing only the cells at *indices_per_pair*
    for each pair (used to split train/holdout for a fold)."""
    N = full.Z.shape[0]
    D = full.Z.shape[2]
    sub_lengths = []
    for idx in indices_per_pair:
        sub_lengths.append(len(idx) if idx is not None else 0)
    C_max = max(sub_lengths) if sub_lengths else 1

    Z = torch.zeros(N, C_max, D, device=device)
    u = torch.zeros(N, C_max, 1, device=device)
    is_pos = torch.zeros(N, C_max, dtype=torch.bool, device=device)
    lengths = torch.zeros(N, dtype=torch.long, device=device)
    mask = torch.zeros(N, C_max, dtype=torch.bool, device=device)

    for i, idx in enumerate(indices_per_pair):
        if idx is None or len(idx) == 0:
            continue
        n_i = len(idx)
        idx_t = torch.from_numpy(idx.astype(np.int64)).to(device)
        Z[i, :n_i] = full.Z[i].index_select(0, idx_t)
        u[i, :n_i] = full.u[i].index_select(0, idx_t)
        is_pos[i, :n_i] = full.is_pos[i].index_select(0, idx_t)
        lengths[i] = n_i
        mask[i, :n_i] = True

    return BatchedData(Z=Z, u=u, is_pos=is_pos, lengths=lengths, mask=mask)


# ---------------------------------------------------------------------------
# Minibatch sampling
# ---------------------------------------------------------------------------

def sample_minibatch(data: BatchedData, batch_size: int,
                     active_mask: torch.Tensor
                     ) -> Tuple[torch.Tensor, torch.Tensor,
                                torch.Tensor, torch.Tensor]:
    """Vectorized per-pair random sampling.

    Returns (Z_b, u_b, is_pos_b, valid_b) each of shape (N, B, ...).
    Inactive pairs get zeros.
    """
    N = data.Z.shape[0]
    D = data.Z.shape[2]
    B = batch_size
    dev = data.Z.device

    lengths_f = data.lengths.float().clamp(min=1)
    rand = torch.rand(N, B, device=dev)
    idx = (rand * lengths_f.unsqueeze(1)).long()           # (N, B)
    idx = idx.clamp(max=data.Z.shape[1] - 1)

    idx_z = idx.unsqueeze(-1).expand(-1, -1, D)            # (N, B, D)
    Z_b = torch.gather(data.Z, 1, idx_z)                   # (N, B, D)
    u_b = torch.gather(data.u, 1, idx.unsqueeze(-1))       # (N, B, 1)
    is_pos_b = torch.gather(data.is_pos, 1, idx)           # (N, B)

    valid_b = (idx < data.lengths.unsqueeze(1)) & active_mask.unsqueeze(1)
    return Z_b, u_b, is_pos_b, valid_b


# ---------------------------------------------------------------------------
# Batched PU loss
# ---------------------------------------------------------------------------

def batched_pu_loss(
    logits: torch.Tensor,       # (N, B)
    is_pos: torch.Tensor,       # (N, B) bool
    pi_values: torch.Tensor,    # (N,) per-pair pi
    valid_mask: torch.Tensor,   # (N, B) bool
    clamp_eps: float = 1e-4,
) -> torch.Tensor:
    """Vectorized nnPU loss. Returns (N,) per-pair scalar losses."""
    U = is_pos & valid_mask
    Neg = (~is_pos) & valid_mask

    alpha_hat = pi_values.clamp(clamp_eps, 1.0 - clamp_eps)  # (N,)
    one_minus_alpha = 1.0 - alpha_hat                          # (N,)

    ell_pos = F.softplus(-logits)  # (N, B)
    ell_neg = F.softplus(logits)   # (N, B)

    def _masked_mean(vals, m):
        count = m.float().sum(dim=1).clamp(min=1)
        return (vals * m.float()).sum(dim=1) / count

    EU_pos = _masked_mean(ell_pos, U)
    EN_pos = _masked_mean(ell_pos, Neg)
    EN_neg = _masked_mean(ell_neg, Neg)

    bracket = EU_pos - one_minus_alpha * EN_pos
    return torch.clamp(bracket, min=0.0) + one_minus_alpha * EN_neg


# ---------------------------------------------------------------------------
# Batched training loop
# ---------------------------------------------------------------------------

def batched_train(
    clfs: BatchedClassifiers,
    optimizer: torch.optim.Optimizer,
    train_data: BatchedData,
    pi_values: torch.Tensor,       # (N,)
    active_mask: torch.Tensor,     # (N,)
    n_iters: int = 500,
    batch_size: int = 512,
    grad_clip: float = 5.0,
    clamp_eps: float = 1e-4,
    val_data: Optional[BatchedData] = None,
    eval_every: int = 200,
):
    """Train all active classifiers for n_iters steps.

    When *val_data* is provided, the validation PU loss is evaluated every
    *eval_every* steps and the best weights per pair are restored at the end
    (matching the best-model-selection behaviour of CLF_train_es).
    """
    N = train_data.Z.shape[0]
    device = train_data.Z.device

    if val_data is not None:
        best_val = torch.full((N,), float("inf"), device=device)
        best_W1 = clfs.W1.data.clone()
        best_b1 = clfs.b1.data.clone()
        best_W2 = clfs.W2.data.clone()
        best_b2 = clfs.b2.data.clone()

    for step in range(1, n_iters + 1):
        Z_b, u_b, is_pos_b, valid_b = sample_minibatch(
            train_data, batch_size, active_mask)

        logits = clfs.forward(Z_b, active_mask, training=True)  # (N, B)

        losses = batched_pu_loss(logits, is_pos_b, pi_values,
                                 valid_b, clamp_eps)             # (N,)

        active_losses = losses[active_mask]
        if active_losses.numel() == 0:
            break
        total_loss = active_losses.sum() #was mean before

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(clfs.parameters(), grad_clip)
        optimizer.step()

        if val_data is not None and step % eval_every == 0:
            with torch.no_grad():
                vlogits = clfs.forward(val_data.Z, active_mask, training=False)
                vloss = batched_pu_loss(
                    vlogits, val_data.is_pos, pi_values,
                    val_data.mask, clamp_eps)
                improved = (vloss < best_val) & active_mask
                if improved.any():
                    best_val[improved] = vloss[improved]
                    best_W1[improved] = clfs.W1.data[improved].clone()
                    best_b1[improved] = clfs.b1.data[improved].clone()
                    best_W2[improved] = clfs.W2.data[improved].clone()
                    best_b2[improved] = clfs.b2.data[improved].clone()

    if val_data is not None:
        clfs.W1.data.copy_(best_W1)
        clfs.b1.data.copy_(best_b1)
        clfs.W2.data.copy_(best_W2)
        clfs.b2.data.copy_(best_b2)


# ---------------------------------------------------------------------------
# Batched prediction
# ---------------------------------------------------------------------------

@torch.no_grad()
def batched_predict(
    clfs: BatchedClassifiers,
    data: BatchedData,
    tau: float = 0.0,
    active_mask: Optional[torch.Tensor] = None,
    chunk_cells: int = 4096,
) -> torch.Tensor:
    """Full-data prediction. Returns (N, C_max) sigmoid probs (0 in padding)."""
    N, C_max, D = data.Z.shape
    if active_mask is None:
        active_mask = torch.ones(N, dtype=torch.bool, device=data.Z.device)

    probs = torch.zeros(N, C_max, device=data.Z.device)

    for start in range(0, C_max, chunk_cells):
        end = min(start + chunk_cells, C_max)
        Z_chunk = data.Z[:, start:end, :]
        logits = clfs.forward(Z_chunk, active_mask, training=False)
        if tau != 0.0:
            logits = logits + tau * data.u[:, start:end, 0]
        probs[:, start:end] = torch.sigmoid(logits)

    probs = probs * data.mask.float()
    return probs


# ---------------------------------------------------------------------------
# Stratified fold construction
# ---------------------------------------------------------------------------

def build_stratified_folds(
    pair_data: List[Optional[dict]],
    k: int,
    seeds: List[int],
) -> List[List[np.ndarray]]:
    """Build stratified folds per pair (pos/neg split separately, then concat).

    Returns fold_indices[pair_idx] = list of k np.ndarrays of local cell indices.
    For None pairs, returns list of k empty arrays.
    """
    result = []
    for i, pd in enumerate(pair_data):
        if pd is None:
            result.append([np.array([], dtype=np.intp) for _ in range(k)])
            continue
        pos_local = pd["pos_local"]
        n_local = len(pos_local)
        local_all = np.arange(n_local)
        pos_idx = local_all[pos_local]
        neg_idx = local_all[~pos_local]
        folds_pos = _make_folds(pos_idx, max(1, min(k, len(pos_idx))),
                                seed=seeds[i])
        folds_neg = _make_folds(neg_idx, max(1, k), seed=seeds[i])
        n_folds = min(len(folds_pos), len(folds_neg))
        folds = [np.concatenate([folds_pos[j], folds_neg[j]])
                 for j in range(n_folds)]
        while len(folds) < k:
            folds.append(np.array([], dtype=np.intp))
        result.append(folds)
    return result


# ---------------------------------------------------------------------------
# Calibration sweep
# ---------------------------------------------------------------------------

def calibration_sweep(
    full_data: BatchedData,
    fold_indices: List[List[np.ndarray]],
    valid_pairs: torch.Tensor,         # (N,) bool
    pi_grid: List[float],
    ctrl_threshold: float,
    clf_iters: int,
    batch_size: int,
    input_dim: int,
    hidden_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    tau: float,
    clamp_eps: float,
    device: torch.device,
) -> Tuple[np.ndarray, torch.Tensor, Dict[str, torch.Tensor], np.ndarray]:
    """Descending pi sweep calibration on fold 0.

    Returns:
        pi_star:      (N,) numpy float
        fold0_preds:  (N, C_max_ho) tensor of sigmoid probs on fold-0 holdout
        saved_weights: dict of saved classifier weight tensors
        n_calib_runs: (N,) numpy int — number of pi levels each pair was trained
    """
    N = full_data.Z.shape[0]

    # Build fold-0 train / holdout splits
    train_idx_list: List[Optional[np.ndarray]] = []
    ho_idx_list: List[Optional[np.ndarray]] = []
    for i in range(N):
        if not valid_pairs[i].item():
            train_idx_list.append(None)
            ho_idx_list.append(None)
            continue
        ho = fold_indices[i][0]
        tr = np.setdiff1d(np.arange(full_data.lengths[i].item()), ho,
                          assume_unique=False)
        train_idx_list.append(tr)
        ho_idx_list.append(ho)

    train_data = _repack_subset(full_data, train_idx_list, device)
    ho_data = _repack_subset(full_data, ho_idx_list, device)

    # State tracking
    pi_star = np.full(N, pi_grid[-1], dtype=np.float64)
    n_calib_runs = np.zeros(N, dtype=np.int32)
    active = valid_pairs.clone()

    saved_weights = {
        "W1": torch.zeros(N, input_dim, hidden_dim, device=device),
        "b1": torch.zeros(N, 1, hidden_dim, device=device),
        "W2": torch.zeros(N, hidden_dim, 1, device=device),
        "b2": torch.zeros(N, 1, 1, device=device),
    }
    best_preds = torch.zeros(N, ho_data.Z.shape[1], device=device)

    for pi_val in pi_grid:
        if not active.any():
            break

        pi_t = torch.full((N,), pi_val, device=device)

        clfs = BatchedClassifiers(N, input_dim, hidden_dim, dropout, device)
        optimizer = torch.optim.AdamW(clfs.parameters(), lr=lr,
                                      weight_decay=weight_decay)

        batched_train(clfs, optimizer, train_data, pi_t, active,
                      n_iters=clf_iters, batch_size=batch_size,
                      grad_clip=grad_clip, clamp_eps=clamp_eps,
                      val_data=ho_data, eval_every=200)

        preds = batched_predict(clfs, ho_data, tau=tau, active_mask=active)

        n_calib_runs[active.cpu().numpy()] += 1

        # Check ctrl_mean per active pair
        ctrl_mask = (~ho_data.is_pos) & ho_data.mask   # (N, C_max_ho)
        ctrl_sum = (preds * ctrl_mask.float()).sum(dim=1)
        ctrl_count = ctrl_mask.float().sum(dim=1).clamp(min=1)
        ctrl_mean = ctrl_sum / ctrl_count

        passes = (ctrl_mean <= ctrl_threshold) & active
        if passes.any():
            pi_star[passes.cpu().numpy()] = pi_val
            best_preds[passes] = preds[passes]
            clfs.save_subset(passes, saved_weights)
            active[passes] = False

    # Pairs that never passed: use last clf and last pi
    if active.any():
        pi_star[active.cpu().numpy()] = pi_grid[-1]
        best_preds[active] = preds[active]
        clfs.save_subset(active, saved_weights)

    return pi_star, best_preds, saved_weights, n_calib_runs


# ---------------------------------------------------------------------------
# OOF folds (1..K-1)
# ---------------------------------------------------------------------------

def run_oof_folds(
    full_data: BatchedData,
    fold_indices: List[List[np.ndarray]],
    valid_pairs: torch.Tensor,
    pi_star: np.ndarray,
    n_folds: int,
    clf_iters: int,
    batch_size: int,
    input_dim: int,
    hidden_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    tau: float,
    clamp_eps: float,
    device: torch.device,
) -> List[Tuple[torch.Tensor, List[Optional[np.ndarray]]]]:
    """Train folds 1..K-1, return list of (preds_tensor, holdout_idx_list)."""
    N = full_data.Z.shape[0]
    pi_t = torch.from_numpy(pi_star.astype(np.float32)).to(device)
    fold_results = []

    for fold_i in range(1, n_folds):
        ho_idx_list: List[Optional[np.ndarray]] = []
        tr_idx_list: List[Optional[np.ndarray]] = []
        for i in range(N):
            if not valid_pairs[i].item():
                ho_idx_list.append(None)
                tr_idx_list.append(None)
                continue
            ho = fold_indices[i][fold_i] if fold_i < len(fold_indices[i]) else np.array([], dtype=np.intp)
            tr = np.setdiff1d(np.arange(full_data.lengths[i].item()), ho,
                              assume_unique=False)
            ho_idx_list.append(ho)
            tr_idx_list.append(tr)

        train_data = _repack_subset(full_data, tr_idx_list, device)
        ho_data = _repack_subset(full_data, ho_idx_list, device)

        clfs = BatchedClassifiers(N, input_dim, hidden_dim, dropout, device)
        optimizer = torch.optim.AdamW(clfs.parameters(), lr=lr,
                                      weight_decay=weight_decay)

        batched_train(clfs, optimizer, train_data, pi_t, valid_pairs,
                      n_iters=clf_iters, batch_size=batch_size,
                      grad_clip=grad_clip, clamp_eps=clamp_eps,
                      val_data=ho_data, eval_every=200)

        preds = batched_predict(clfs, ho_data, tau=tau, active_mask=valid_pairs)
        fold_results.append((preds, ho_idx_list))

    return fold_results


# ---------------------------------------------------------------------------
# Validation predictions
# ---------------------------------------------------------------------------

def _run_val_predictions(
    pair_data: List[Optional[dict]],
    valid_pairs: torch.Tensor,
    pi_star: np.ndarray,
    saved_weights: Dict[str, torch.Tensor],
    input_dim: int,
    hidden_dim: int,
    dropout: float,
    tau: float,
    device: torch.device,
) -> List[Optional[np.ndarray]]:
    """Predict on validation data for each pair using saved fold-0 classifiers."""
    N = len(pair_data)

    # Build val BatchedData
    val_data_list: List[Optional[dict]] = []
    for i, pd in enumerate(pair_data):
        if pd is None or pd.get("Z_va") is None:
            val_data_list.append(None)
            continue
        val_data_list.append({
            "Z_local": pd["Z_va"],
            "u_local": pd["u_va"],
            "pos_local": pd["pos_va"],
        })

    has_val = any(v is not None for v in val_data_list)
    if not has_val:
        return [None] * N

    latent_dim = input_dim
    val_bd, val_valid = build_batched_data(val_data_list, latent_dim, device)

    clfs = BatchedClassifiers(N, input_dim, hidden_dim, dropout, device)
    clfs.load_from_saved(saved_weights)

    active = valid_pairs & val_valid
    preds = batched_predict(clfs, val_bd, tau=tau, active_mask=active)

    results: List[Optional[np.ndarray]] = []
    for i in range(N):
        if not active[i].item():
            results.append(None)
            continue
        n_i = val_bd.lengths[i].item()
        results.append(preds[i, :n_i].cpu().numpy().astype(np.float32))
    return results


# ---------------------------------------------------------------------------
# Top-level pipeline
# ---------------------------------------------------------------------------

def run_batched_clf_pipeline(
    Z_train_full: np.ndarray,
    u_train: np.ndarray,
    pert_train: np.ndarray,
    ct_train: np.ndarray,
    ctrl_cond: str,
    ct_cats: List[str],
    pert_nc: List[str],
    *,
    latent_dim: int,
    hidden_dim: int = 128,
    dropout: float = 0.1,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
    clf_iters: int = 500,
    batch_size: int = 512,
    clf_tau: float = 0.5,
    init_pi: float = 0.5,
    ctrl_threshold: float = 0.15,
    oof_k: int = 4,
    grad_clip: float = 5.0,
    clamp_eps: float = 1e-4,
    seed: int = 42,
    device: Optional[torch.device] = None,
    # Validation data
    Z_val_full: Optional[np.ndarray] = None,
    u_val: Optional[np.ndarray] = None,
    pert_val: Optional[np.ndarray] = None,
    ct_val: Optional[np.ndarray] = None,
    idx_va_per_pair: Optional[List] = None,
) -> dict:
    """GPU-batched classifier pipeline.

    Returns dict with same keys as the joblib version:
        r_oof_by_ctpert:     {(ct, pert): np.ndarray(N_train,)}
        val_preds_by_ctpert: {(ct, pert): dict(idx_va, is_pos_va, r_va)}
        results_list:        list of per-pair result dicts (for logging)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from gpae.utils.utils import _stable_seed

    t0 = time.time()
    n_tr = len(Z_train_full)
    ctpert_keys = [(ct, p) for ct in ct_cats for p in pert_nc]

    # ---- encoding maps ----
    _all_perts = [ctrl_cond] + pert_nc
    _pert_enc = {p: i for i, p in enumerate(_all_perts)}
    _ctrl_int = _pert_enc[ctrl_cond]
    _ct_enc = {c: i for i, c in enumerate(ct_cats)}
    _pt_tr_int = np.array([_pert_enc[p] for p in pert_train], dtype=np.int32)
    _ct_tr_int = np.array([_ct_enc[c] for c in ct_train], dtype=np.int32)

    if pert_val is not None:
        _pt_va_int = np.array([_pert_enc[p] for p in pert_val], dtype=np.int32)
        _ct_va_int = np.array([_ct_enc[c] for c in ct_val], dtype=np.int32)

    # ---- pre-slice per-pair data ----
    pair_data: List[Optional[dict]] = []
    for ct, p in ctpert_keys:
        ct_i = _ct_enc[ct]
        p_i = _pert_enc[p]
        m_tr = (_ct_tr_int == ct_i) & ((_pt_tr_int == p_i) | (_pt_tr_int == _ctrl_int))
        idx_m = np.where(m_tr)[0]
        if idx_m.size == 0:
            pair_data.append(None)
            continue

        pd = dict(
            idx_m=idx_m,
            Z_local=Z_train_full[idx_m].copy(),
            u_local=u_train[idx_m].copy(),
            pos_local=(_pt_tr_int[idx_m] != _ctrl_int),
        )

        # Validation slice
        if pert_val is not None:
            m_va = (_ct_va_int == ct_i) & ((_pt_va_int == p_i) | (_pt_va_int == _ctrl_int))
            if m_va.any():
                pd["idx_va"] = np.where(m_va)[0]
                pd["Z_va"] = Z_val_full[m_va].copy()
                pd["u_va"] = u_val[m_va].copy()
                pd["pos_va"] = (pert_val[m_va] != ctrl_cond)
            else:
                pd["idx_va"] = None
                pd["Z_va"] = None
                pd["u_va"] = None
                pd["pos_va"] = None
        else:
            pd["idx_va"] = None
            pd["Z_va"] = None
            pd["u_va"] = None
            pd["pos_va"] = None

        pair_data.append(pd)

    N = len(pair_data)

    # ---- build GPU tensors ----
    full_bd, valid_pairs = build_batched_data(pair_data, latent_dim, device)

    # ---- stratified folds ----
    seeds = [_stable_seed(ct, p, base=seed) for ct, p in ctpert_keys]
    fold_indices = build_stratified_folds(pair_data, oof_k, seeds)

    # ---- pi grid ----
    pi_grid = list(np.arange(float(init_pi), 1e-3, -0.05).round(6)) + [1e-4]

    # ---- calibration sweep (fold 0) ----
    print(f"[batched_clf] calibration sweep: {len(pi_grid)} pi levels, "
          f"{int(valid_pairs.sum())} active pairs")
    pi_star, fold0_preds, saved_weights, n_calib_runs = calibration_sweep(
        full_data=full_bd,
        fold_indices=fold_indices,
        valid_pairs=valid_pairs,
        pi_grid=pi_grid,
        ctrl_threshold=ctrl_threshold,
        clf_iters=clf_iters,
        batch_size=batch_size,
        input_dim=latent_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        tau=clf_tau,
        clamp_eps=clamp_eps,
        device=device,
    )
    print(f"[batched_clf] calibration done. "
          f"pi_star range: [{pi_star[valid_pairs.cpu().numpy()].min():.4f}, "
          f"{pi_star[valid_pairs.cpu().numpy()].max():.4f}]")

    # ---- OOF folds 1..K-1 ----
    print(f"[batched_clf] running {oof_k - 1} OOF folds…")
    oof_fold_results = run_oof_folds(
        full_data=full_bd,
        fold_indices=fold_indices,
        valid_pairs=valid_pairs,
        pi_star=pi_star,
        n_folds=oof_k,
        clf_iters=clf_iters,
        batch_size=batch_size,
        input_dim=latent_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        tau=clf_tau,
        clamp_eps=clamp_eps,
        device=device,
    )

    # ---- validation predictions ----
    val_preds_list = _run_val_predictions(
        pair_data, valid_pairs, pi_star, saved_weights,
        latent_dim, hidden_dim, dropout, clf_tau, device,
    )

    # ---- unscatter OOF predictions to per-pair arrays ----
    r_oof_by_ctpert: Dict[Tuple[str, str], np.ndarray] = {}
    val_preds_by_ctpert: Dict[Tuple[str, str], dict] = {}
    results_list = []

    for i, (ct, p) in enumerate(ctpert_keys):
        pd = pair_data[i]
        arr = np.zeros(n_tr, dtype=np.float32)

        if pd is not None:
            idx_m = pd["idx_m"]

            # Fold 0 holdout predictions
            ho0 = fold_indices[i][0]
            n_ho0 = len(ho0)
            if n_ho0 > 0:
                arr[idx_m[ho0]] = fold0_preds[i, :n_ho0].cpu().numpy().astype(np.float32)

            # Folds 1..K-1 predictions
            for fold_preds, ho_idx_list in oof_fold_results:
                ho_local = ho_idx_list[i]
                if ho_local is not None and len(ho_local) > 0:
                    n_ho = len(ho_local)
                    arr[idx_m[ho_local]] = fold_preds[i, :n_ho].cpu().numpy().astype(np.float32)

        r_oof_by_ctpert[(ct, p)] = arr

        # Validation
        r_va = val_preds_list[i]
        idx_va = pd["idx_va"] if pd is not None else None
        pos_va = pd["pos_va"] if pd is not None else None
        val_preds_by_ctpert[(ct, p)] = dict(
            idx_va=idx_va, is_pos_va=pos_va, r_va=r_va)

        # Per-pair result dict (for logging compatibility)
        results_list.append(dict(
            ct=ct, pert=p,
            pi_star=float(pi_star[i]),
            n_calib_runs=int(n_calib_runs[i]),
            final_ctrl_mean=float("nan"),
            final_val_loss=float("nan"),
            fold_val_losses=[],
            wall_s=0.0,
        ))

    wall = time.time() - t0
    print(f"[batched_clf] total pipeline: {wall / 60:.1f} min")

    return dict(
        r_oof_by_ctpert=r_oof_by_ctpert,
        val_preds_by_ctpert=val_preds_by_ctpert,
        results_list=results_list,
        wall_s=wall,
    )
