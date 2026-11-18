"""AMP-enabled AE training.

train_amp is a copy of train() from src/train/ae.py with torch.cuda.amp
autocast wrapping the forward/backward pass (bfloat16 on GH100/H100,
no-op on CPU).  The original train() in ae.py is unchanged.
"""
import math
import torch
from pathlib import Path
from tqdm import tqdm


def train_amp(
    outdir,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    trainloader,
    logger,
    n_iters: int,
    eval_freq: int,
    logs_freq: int,
    cache_freq: int,
    logs_freq_heavy: int = 100,
    restore_path=None,
    validloader=None,
    scheduler=None,
    device=None,
    patience: int = 1000000,
    tag: str = "EM",
):
    """AMP-enabled AE training. Uses bfloat16 autocast on CUDA (GH100/H100-safe).
    Falls back to standard float32 on CPU or when bfloat16 is not supported.
    Interface is identical to train() in src/train/ae.py; the original is unchanged."""
    from gpae.train.ae import check_loss, mse_nonzero, mean_pearson_per_cell

    if device is None:
        device = torch.device("cpu")

    _cc = torch.cuda.get_device_capability(device) if torch.cuda.is_available() and str(device) != "cpu" else (0, 0)
    use_amp = (torch.cuda.is_available()
               and str(device) != "cpu"
               and torch.cuda.is_bf16_supported()
               and _cc[0] >= 8)
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    print(f"[train_amp] AMP={'bfloat16' if use_amp else 'disabled (float32)'} on {device} (cc={_cc[0]}.{_cc[1]})")

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cache_dir = outdir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = cache_dir / "last.pt"
    best_ckpt = cache_dir / "model.pt"

    step = 0
    best_eval_loss = math.inf

    if restore_path is not None and Path(restore_path).exists():
        checkpoint = torch.load(restore_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optim_state"])
        step = checkpoint.get("step", 0)
        best_eval_loss = checkpoint.get("best_eval_loss", math.inf)
        print(f"[train_amp] Restored from {restore_path}: step={step}")

    pbar = tqdm(range(step, n_iters), initial=step, total=n_iters)
    bad_eval_steps = 0

    for step in pbar:
        model.train()
        # A loader built with emit_categories=True yields a third element -- the (CT x pert)
        # category code of every sampled cell -- which per-category reconstruction weights need.
        # Unpacking by length keeps the default 2-tuple path untouched.
        _b = trainloader.step()
        X, log_lib, cat_idx = (_b if len(_b) == 3 else (_b[0], _b[1], None))
        X = X.to(device, non_blocking=True)
        if log_lib is not None:
            log_lib = log_lib.to(device, non_blocking=True)
        if cat_idx is not None:
            cat_idx = cat_idx.to(device, non_blocking=True)

        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            loss, comps, outputs = model(X, log_lib=log_lib, cat_idx=cat_idx)
        loss_val = loss.mean().float()
        check_loss(loss_val)
        loss_val.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()

        if step % logs_freq == 0:
            recon = outputs.recon.float()
            X_f = X.float()
            zero_rate = (X_f == 0).float().mean().item()
            recon_zero = (recon == 0).float().mean().item()
            nonzero_mse = mse_nonzero(X_f, recon).item()
            nonzero_corr = mean_pearson_per_cell(X_f, recon).item()
            logger.log({
                "mode": "train",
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
                f"{tag}/train/lr":           (scheduler.get_last_lr()[0] if scheduler
                                              else optimizer.param_groups[0]["lr"]),
            })

        if validloader is not None and step % eval_freq == 0:
            model.eval()
            with torch.no_grad():
                _v = validloader.step()
                x_val, val_log_lib, val_cat = (_v if len(_v) == 3 else (_v[0], _v[1], None))
                x_val = x_val.to(device)
                if val_log_lib is not None:
                    val_log_lib = val_log_lib.to(device)
                if val_cat is not None:
                    val_cat = val_cat.to(device)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    val_loss, val_comps, outputs = model(x_val, log_lib=val_log_lib,
                                                         cat_idx=val_cat)
                val_loss_val = val_loss.mean().float()
                check_loss(val_loss_val)
                recon = outputs.recon.float()
                x_val_f = x_val.float()
                nonzero_val_mse = mse_nonzero(x_val_f, recon).item()
                nonzero_val_corr = mean_pearson_per_cell(x_val_f, recon).item()
                logger.log({
                    "mode": "eval",
                    f"{tag}/eval/step":          step,
                    f"{tag}/eval/loss":          val_loss_val.item(),
                    f"{tag}/eval/total":         val_comps.total.item(),
                    f"{tag}/eval/mse":           val_comps.mse.item(),
                    f"{tag}/eval/pinball":       val_comps.pinball.item(),
                    f"{tag}/eval/bern":          val_comps.bern.item(),
                    f"{tag}/eval/reg":           val_comps.reg.item(),
                    f"{tag}/eval/nonzero_mse":   nonzero_val_mse,
                    f"{tag}/eval/nonzero_corr":  nonzero_val_corr,
                })

            if val_loss_val.item() < best_eval_loss:
                best_eval_loss = val_loss_val.item()
                bad_eval_steps = 0
                torch.save({
                    "model_state": model.state_dict(),
                    "step": step, "best_eval_loss": best_eval_loss,
                }, best_ckpt, _use_new_zipfile_serialization=False)
            else:
                bad_eval_steps += 1
                if bad_eval_steps >= patience:
                    print(f"[train_amp] Early stopping at step {step}.")
                    break

        if step % cache_freq == 0:
            torch.save({
                "model_state": model.state_dict(),
                "step": step, "best_eval_loss": best_eval_loss,
            }, last_ckpt, _use_new_zipfile_serialization=False)

    final_ckpt = {
        "model_state": model.state_dict(),
        "step": step, "best_eval_loss": best_eval_loss,
    }
    torch.save(final_ckpt, last_ckpt, _use_new_zipfile_serialization=False)
    print(f"[train_amp] complete at step {step}, best eval loss={best_eval_loss}.")
