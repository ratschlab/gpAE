"""Decode a gpAE latent back to gene expression.

The inverse of encoding. It takes a latent h5ad in the format `gpAE train` (or `gpAE encode`)
writes -- cells x latent dims, one row per cell -- and writes an h5ad of gene expression in the
log1p-CP10K space of adata.X.

The latent does not have to be the one gpAE produced. Anything in the same format works:
a trajectory model's output, an interpolation between two states, a latent with one
dimension shifted. That is the point of the command -- edit the embedding however you
like, then ask the trained decoder what expression it corresponds to.

    gpAE decode --latent <iter1>/encoded_cells_my_experiment__all_iter1.h5ad \\
        --config conf/experiment/my_experiment.yaml \\
        --checkpoint <iter1>/finetuned_model.pt --out decoded.h5ad

with <iter1> = <paths.root_dir>/results/my_experiment/probe_loop_1/stats/iter_1, where a run
of the default recipe writes its latent and checkpoint.

Library size
------------
Both backbones need one, for different reasons, and both read it from a column of the
latent h5ad's obs when ``--library`` names one (``--library obs``: the config's
lib_size_column):

* hurdle-CRPS, only when trained with ``lib_size_conditioning``: the decoder was given a
  standardised log-library alongside the code. The checkpoint carries the train split's
  ``lib_mean``/``lib_std``; ``--library mean`` (default) passes zeros, i.e. an
  average-library cell.
* NB-VAE: scVI decodes to counts (``px.mean = px_scale * library``), so a library is
  needed to leave latent space -- but the output is then re-normalised to CP10K, which
  cancels it exactly. So ``--library`` changes nothing here unless you want the count
  scale itself. It is accepted for symmetry and for future count-space output.
"""
import argparse
import os

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import yaml

from gpae.utils.loading import load_model
from gpae.utils.utils import standardize_log_lib


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--latent", required=True, help="latent h5ad (cells x latent dims)")
    ap.add_argument("--config", required=True, help="the run's experiment YAML")
    ap.add_argument("--checkpoint", required=True, help=".pt from gpAE train")
    ap.add_argument("--out", required=True, help="output h5ad of gene expression")
    ap.add_argument("--n-genes", type=int, default=None,
                    help="genes the model was trained on; read from the reference h5ad "
                         "(--reference, or the config's data file) if not given")
    ap.add_argument("--reference", default=None,
                    help="h5ad to take var_names (and library sizes) from; defaults to "
                         "the config's data path")
    ap.add_argument("--library", default="mean",
                    help="'mean' (default: the training mean / 1e4), a number, or the "
                         "name of a column in the latent's obs to read per-cell totals "
                         "from (e.g. total_umi). 'obs' uses the config's lib_size_column.")
    ap.add_argument("--recon-strategy", default="median",
                    choices=["median", "mean", "sample"],
                    help="hurdle-CRPS only: point estimate from the quantile head")
    ap.add_argument("--zero-gate", dest="zero_gate", default="expected",
                    choices=["expected", "sample"],
                    help="hurdle-CRPS only: 'expected' (default) is deterministic, so two "
                         "decodes of the same latent agree and an edit can be compared "
                         "against a baseline; 'sample' draws the zero gate and reproduces "
                         "the data's zero-inflation, as training and reconstruct.py do")
    ap.add_argument("--batch", type=int, default=2048)
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(open(a.config))
    lat = ad.read_h5ad(a.latent)
    Z = np.asarray(lat.X, dtype=np.float32)
    print(f"[decode] latent: {Z.shape[0]} cells x {Z.shape[1]} dims")

    ld = int(cfg["model"]["latent_dim"])
    if Z.shape[1] != ld:
        raise SystemExit(
            f"[decode] latent has {Z.shape[1]} dims but the model was trained with "
            f"{ld}. An edited embedding must keep the same dimension and column order.")

    ref = None
    ref_path = a.reference or os.path.join(cfg["data"]["processed_dir"],
                                           cfg["data"]["processed_file_name"])
    try:
        ref = ad.read_h5ad(ref_path, backed="r")
    except Exception as e:
        if a.n_genes is None:
            raise SystemExit(f"[decode] need --n-genes: could not read {ref_path} ({e})")
        print(f"[decode] no reference h5ad ({e}); output var_names will be positional")
    n_genes = a.n_genes or ref.n_vars
    var_names = list(ref.var_names) if ref is not None else [f"gene{i}" for i in range(n_genes)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(a.checkpoint, cfg, n_genes=n_genes, device=device)
    backbone = str(cfg["model"].get("backbone", "hurdle_crps"))
    print(f"[decode] backbone={backbone}, {n_genes} genes, device={device}")

    # ---- library size -------------------------------------------------------------
    lib_vals = None
    if a.library != "mean":
        col = cfg["model"].get("lib_size_column") if a.library == "obs" else a.library
        if col and col in lat.obs.columns:
            lib_vals = lat.obs[col].to_numpy(dtype=np.float64)
            print(f"[decode] library from latent obs['{col}']")
        else:
            try:
                lib_vals = np.full(Z.shape[0], float(a.library))
                print(f"[decode] library fixed at {float(a.library):g} for every cell")
            except ValueError:
                raise SystemExit(
                    f"[decode] --library {a.library!r}: not a number and not a column in "
                    f"the latent's obs. Available: {list(lat.obs.columns)}")

    log_lib_t = None
    if backbone != "nb_vae" and bool(cfg["model"].get("lib_size_conditioning", False)):
        lm, ls = ckpt.get("lib_mean"), ckpt.get("lib_std")
        if lib_vals is None:
            std = np.zeros(Z.shape[0], dtype=np.float32)     # average-library cell
            print("[decode] lib-size conditioning: using the training mean (log_lib = 0)")
        else:
            if lm is None or ls is None:
                raise SystemExit(
                    "[decode] the checkpoint has no lib_mean/lib_std, so a per-cell "
                    "library cannot be standardised the way training did. Use "
                    "--library mean, or a checkpoint from `gpAE train`, which stores them.")
            std, _, _ = standardize_log_lib(np.log1p(lib_vals), lm, ls)
            print(f"[decode] lib-size conditioning: standardised with the checkpoint's "
                  f"mean={lm:.3f} std={ls:.3f}")
        log_lib_t = torch.tensor(std, dtype=torch.float32, device=device)

    # ---- decode -------------------------------------------------------------------
    out = []
    with torch.no_grad():
        for s in range(0, Z.shape[0], a.batch):
            zb = torch.from_numpy(Z[s:s + a.batch]).to(device)
            if backbone == "nb_vae":
                libb = (torch.tensor(lib_vals[s:s + a.batch], dtype=torch.float32,
                                     device=device) if lib_vals is not None else None)
                xb = model.decode(zb, library=libb)
            else:
                llb = log_lib_t[s:s + a.batch] if log_lib_t is not None else None
                xb = model.decode(zb, log_lib=llb, recon_strategy=a.recon_strategy,
                                  zero_gate=a.zero_gate)
            out.append(xb.cpu().numpy())
    X = np.vstack(out)

    dec = sc.AnnData(X=X, obs=lat.obs.copy(),
                     var=pd.DataFrame(index=var_names))
    dec.uns["gpae_decode"] = {
        "backbone": backbone, "checkpoint": os.path.abspath(a.checkpoint),
        "latent": os.path.abspath(a.latent), "recon_strategy": a.recon_strategy, "zero_gate": a.zero_gate,
        "library": a.library,
        "space": "log1p CP10K (the space of adata.X)",
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    dec.write(a.out)
    print(f"[decode] wrote {dec.shape[0]} x {dec.shape[1]} to {a.out}")
    print(f"[decode] mean {X.mean():.4f}, nonzero {(X > 0).mean():.1%} "
          f"(log1p CP10K, the space of adata.X)")


if __name__ == "__main__":
    main()
