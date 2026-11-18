import torch
import numpy as np
from pathlib import Path
from typing import Protocol
from tqdm import tqdm
import math


class Logger(Protocol):
    def log(self, mode: str, step: int, **metrics) -> None:
        ...
    def flush(self) -> None:
        ...

def check_loss(value: torch.Tensor):
    if not torch.isfinite(value).all():
        raise ValueError(f"Loss is not finite: {value}")

class AELoader(Protocol):
    def step(self) -> torch.Tensor: ...


def mse_nonzero(x, x_recon, batch=None):
    if batch is None or batch >= x.shape[0]:
        mask = (x != 0)
        if mask.sum() == 0:
            return torch.tensor(0.0, device=x.device)
        error = (x - x_recon) ** 2
        return error[mask].mean()

    n_batches = min(10, x.shape[0] // batch)
    perm = torch.randperm(x.shape[0])
    mse_list = []
    for i in range(n_batches):
        idx = perm[i * batch: (i + 1) * batch]
        x_batch = x[idx]
        x_recon_batch = x_recon[idx]
        mask = (x_batch != 0)
        if mask.sum() == 0:
            mse_val = torch.tensor(0.0, device=x.device)
        else:
            error = (x_batch - x_recon_batch) ** 2
            mse_val = error[mask].mean()
        mse_list.append(mse_val)
    return sum(mse_list) / len(mse_list)


def mean_pearson_per_cell(x: torch.Tensor,
                          x_recon: torch.Tensor,
                          eps: float = 1e-8) -> torch.Tensor:
    M = (x != 0).float()
    n_nonzero = M.sum(dim=1)

    inv_n = torch.where(n_nonzero > 0,
                        1.0 / n_nonzero,
                        torch.zeros_like(n_nonzero))

    mu_x = (x * M).sum(dim=1) * inv_n
    mu_y = (x_recon * M).sum(dim=1) * inv_n

    xm = (x - mu_x.unsqueeze(1)) * M
    ym = (x_recon - mu_y.unsqueeze(1)) * M

    cov = (xm * ym).sum(dim=1)
    var_x = (xm * xm).sum(dim=1)
    var_y = (ym * ym).sum(dim=1)

    r = cov / (torch.sqrt(var_x * var_y) + eps)

    valid = n_nonzero >= 2
    if valid.sum() == 0:
        return torch.tensor(0.0, device=x.device)

    return r[valid].mean()


def compute_1d_wasserstein(x: torch.Tensor, x_recon: torch.Tensor):
    x_sorted, _ = torch.sort(x, dim=0)
    x_recon_sorted, _ = torch.sort(x_recon, dim=0)
    return torch.mean(torch.abs(x_sorted - x_recon_sorted))


def train(
    outdir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    trainloader: AELoader,
    logger: Logger,
    n_iters: int,
    eval_freq: int,
    logs_freq: int,
    cache_freq: int,
    logs_freq_heavy: int = 100,
    restore_path: Path = None,
    validloader: AELoader = None,
    scheduler: torch.optim.lr_scheduler._LRScheduler = None,
    device: torch.device | str | None = None,
    patience: int = 1000000,
    tag: str = "EM",
):
    if device is None:
        device = torch.device("cpu")

    outdir.mkdir(parents=True, exist_ok=True)
    cache_dir = outdir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    last_ckpt = cache_dir / "last.pt"
    best_ckpt = cache_dir / "model.pt"

    step = 0
    best_eval_loss = math.inf

    if restore_path is not None and restore_path.exists():
        checkpoint = torch.load(restore_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optim_state"])
        step = checkpoint.get("step", 0)
        best_eval_loss = checkpoint.get("best_eval_loss", math.inf)
        print(f"Restored from {restore_path}: step={step}, best_eval_loss={best_eval_loss}")

    pbar = tqdm(range(step, n_iters), initial=step, total=n_iters)
    bad_eval_steps = 0

    for step in pbar:
        model.train()

        X, log_lib = trainloader.step()
        X = X.to(device, non_blocking=True)
        if log_lib is not None:
            log_lib = log_lib.to(device, non_blocking=True)

        optimizer.zero_grad()
        loss, comps, outputs = model(X, log_lib=log_lib)

        loss_val = loss.mean()
        check_loss(loss_val)
        loss_val.backward()
        optimizer.step()
        scheduler.step() if scheduler else None

        if step % logs_freq == 0:
            recon = outputs.recon
            zero_rate = (X == 0).float().mean().item()
            recon_zero = (recon == 0).float().mean().item()
            nonzero_mse = mse_nonzero(X, recon).item()
            nonzero_corr = mean_pearson_per_cell(X, recon).item()

            logger.log({
                "mode":               "train",
                f"{tag}/train/step":         step,
                f"{tag}/train/total":        comps.total.item(),
                f"{tag}/train/mse":          comps.mse.item(),
                f"{tag}/train/pinball":      comps.pinball.item(),
                f"{tag}/train/bern":         comps.bern.item(),
                f"{tag}/train/reg":          comps.reg.item(),
                f"{tag}/train/nonzero_mse":  nonzero_mse,
                f"{tag}/train/nonzero_corr": nonzero_corr,
                f"{tag}/train/zero_rate":    zero_rate,
                f"{tag}/train/recon_zero":   recon_zero,
                f"{tag}/train/lr":           scheduler.get_last_lr()[0] if scheduler
                                      else optimizer.param_groups[0]["lr"],
            })

        if validloader is not None and step % eval_freq == 0:
            model.eval()
            with torch.no_grad():
                x_val, val_log_lib = validloader.step()
                x_val = x_val.to(device)
                if val_log_lib is not None:
                    val_log_lib = val_log_lib.to(device)

                val_loss, val_comps, outputs = model(x_val, log_lib=val_log_lib)
                val_loss_val = val_loss.mean()
                check_loss(val_loss_val)

                recon = outputs.recon
                nonzero_val_mse = mse_nonzero(x_val, recon).item()
                nonzero_val_corr = mean_pearson_per_cell(x_val, recon).item()
                w_dist_val = (compute_1d_wasserstein(x_val, recon).item()
                              if step % logs_freq_heavy == 0 else float("nan"))

                logger.log({
                    "mode":               "eval",
                    f"{tag}/eval/step":          step,
                    f"{tag}/eval/loss":          val_loss_val.item(),
                    f"{tag}/eval/total":         val_comps.total.item(),
                    f"{tag}/eval/mse":           val_comps.mse.item(),
                    f"{tag}/eval/pinball":       val_comps.pinball.item(),
                    f"{tag}/eval/bern":          val_comps.bern.item(),
                    f"{tag}/eval/reg":           val_comps.reg.item(),
                    f"{tag}/eval/nonzero_mse":   nonzero_val_mse,
                    f"{tag}/eval/nonzero_corr":  nonzero_val_corr,
                    f"{tag}/eval/wsdist":        w_dist_val,
                })

            if val_loss_val.item() < best_eval_loss:
                best_eval_loss = val_loss_val.item()
                bad_eval_steps = 0
                torch.save({
                    "model_state": model.state_dict(),
                    "step": step,
                    "best_eval_loss": best_eval_loss
                }, best_ckpt, _use_new_zipfile_serialization=False)
            else:
                bad_eval_steps += 1
                if bad_eval_steps >= patience:
                    print(f"Early stopping at step {step} – no val-loss improvement.")
                    break

        if step % cache_freq == 0:
            checkpoint = {
                "model_state": model.state_dict(),
                "step": step,
                "best_eval_loss": best_eval_loss,
            }
            torch.save(checkpoint, last_ckpt, _use_new_zipfile_serialization=False)

    final_ckpt = {
        "model_state": model.state_dict(),
        "step": step,
        "best_eval_loss": best_eval_loss,
    }
    torch.save(final_ckpt, last_ckpt, _use_new_zipfile_serialization=False)
    print(f"Training complete at step {step}, best eval loss={best_eval_loss}.")


def _make_folds(indices: np.ndarray, k: int, seed: int = 0):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(indices)
    folds = np.array_split(perm, k)
    return folds
