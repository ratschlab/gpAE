"""Encode the FINAL model of an optional-refinement run behind a bitwise anchor -- `gpAE encode-final`.

A run with max_outer_iters N >= 2 encodes the START of each outer iteration: all_iterN is the
model after continuation N-1 (iter_{N-1}/finetuned_model.pt). It then trains continuation N and
saves iter_N/finetuned_model.pt -- the final model -- without ever encoding it. This script
encodes it, the way the pipeline encodes (same cohort, same encoder input, same batching):

  - data + filter: gpae.utils.loading.load_and_filter_data, the pipeline's cohort
  - model build:   the backbone branch of gpae.scripts.reconstruct.main
  - encode:        gpae.utils.utils._encode_batched (train_gpae.py's encode), on layers['counts']
                   for NB-VAE and on .X for hurdle-CRPS, as train_gpae.py does

and refuses to write the final latent unless an ANCHOR holds first: the re-encode of
iter_{N-1}/finetuned_model.pt must reproduce the stored all_iterN latent to within
ENC_ANCHOR_TOL (default 0.0, i.e. bitwise). On failure it exits 3 after writing the anchor
re-encode and the anchor JSON (for diagnosis), and the final latent is not written. The output
latent has the stored latent's cells, order, obs and var.

Settings:
  - the Hydra config dir is this package's gpae/conf. ENC_GPAE_CONF overrides it (an absolute
    dir holding reconstruct_gex.yaml);
  - a CPU run is refused by default, because a GPU-encoded latent cannot be reproduced bitwise
    on a CPU. +enc.allow_cpu=true allows it, for a run that was itself encoded on a CPU;
  - +enc.iteration=N (default 3) names the JSON keys and uns notes after the run's last outer
    iteration N;
  - the final latent's uns note reads "encode of <checkpoint> (after continuation N = the final
    model)".
tests/test_encode_final.py runs it end to end on a tiny pipeline run of each backbone.

    gpAE encode-final --experiment <exp>            (finds the files; see `gpAE encode-final -h`)

or directly:

    python encode_final.py experiment=<exp> [hydra.searchpath=[file://<dir>/conf]] \
        +enc.anchor_ckpt=<...iter_2/finetuned_model.pt> +enc.anchor_latent=<...iter_3/..._all_iter3.h5ad> \
        +enc.new_ckpt=<...iter_3/finetuned_model.pt> +enc.out_h5ad=<new file> +enc.anchor_out_h5ad=<new file>
"""
import os
import sys
import json
from pathlib import Path

import numpy as np
import torch
import anndata as ad
import hydra
from omegaconf import DictConfig, OmegaConf

from gpae.utils.loading import load_and_filter_data
from gpae.utils.utils import _encode_batched, resolve_quantiles
from gpae.models.ae import AutoEncoder

CONF_DIR = os.environ.get("ENC_GPAE_CONF") or str(Path(__file__).resolve().parents[1] / "conf")
if not (os.path.isabs(CONF_DIR) and os.path.isfile(os.path.join(CONF_DIR, "reconstruct_gex.yaml"))):
    sys.exit(f"FATAL: ENC_GPAE_CONF='{CONF_DIR}' is not an absolute gpae/conf dir with reconstruct_gex.yaml")
ANCHOR_TOL = float(os.environ.get("ENC_ANCHOR_TOL", "0.0"))


def build_model(cfg, adata, device):
    _backbone = str(getattr(cfg.model, "backbone", "hurdle_crps"))
    _lib_cond = bool(getattr(cfg.model, "lib_size_conditioning", False))
    if _backbone == "nb_vae":
        from gpae.models.nb_vae import NBVAE
        model = NBVAE(
            input_dim=adata.n_vars,
            latent_dim=cfg.model.latent_dim,
            hidden_units=list(cfg.model.hidden_units),
            n_layers=int(getattr(cfg.model, "n_layers", 2)),
            beta_kl=float(getattr(cfg.model, "beta_kl", 1.0)),
            dropout=cfg.model.dropout,
            recon_weights=None,
            likelihood=str(getattr(cfg.model, "likelihood", "nb")),
            dispersion=str(getattr(cfg.model, "dispersion", "gene")),
            kl_warmup_iters=int(getattr(cfg.model, "kl_warmup_iters", 0)),
        ).to(device)
        src = adata.layers[str(getattr(cfg.model, "counts_layer", "counts"))]
    else:
        resolved_quantiles = resolve_quantiles(cfg.train_params)
        model = AutoEncoder(
            input_dim=adata.n_vars,
            latent_dim=cfg.model.latent_dim,
            hidden_units=list(cfg.model.hidden_units),
            quantiles=resolved_quantiles,
            recon_strategy=getattr(cfg.train_params, "reconstruction", "sample"),
            beta=cfg.model.beta,
            dropout=cfg.model.dropout,
            lib_size_conditioning=_lib_cond,
        ).to(device)
        src = adata.X
    return model, src, _backbone


def encode(model, ckpt, src, device):
    # the run's own checkpoint; weights_only=False, torch's default before 2.6, loads it on any torch
    st = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(st["model_state"])
    return _encode_batched(model, src, device)


def write_like(ref, Z_aligned, path, note):
    if os.path.exists(path):
        raise SystemExit(f"FATAL: {path} exists -- refusing to overwrite")
    out = ad.AnnData(X=Z_aligned.astype(ref.X.dtype), obs=ref.obs.copy(), var=ref.var.copy())
    out.uns["lean_note"] = note
    out.write_h5ad(path)
    print(f"wrote {path}")


def stats(Z, Zref, ck, n=3):
    d = np.abs(Z.astype(np.float64) - Zref)
    return {
        "ckpt": str(ck),
        f"max_abs_diff_vs_all_iter{n}": float(d.max()),
        f"mean_abs_diff_vs_all_iter{n}": float(d.mean()),
        "frac_exact_equal": float((d == 0).mean()),
        "latent_std_mean": float(Z.std(axis=0).mean()),
        "ref_latent_std_mean": float(Zref.std(axis=0).mean()),
        f"corr_flat_vs_all_iter{n}": float(np.corrcoef(Z.ravel()[:5_000_000], Zref.ravel()[:5_000_000])[0, 1]),
    }


@hydra.main(version_base=None, config_path=CONF_DIR, config_name="reconstruct_gex")
def main(cfg: DictConfig):
    torch.manual_seed(42); np.random.seed(42)
    # The run's last outer iteration N: the anchor is iter_{N-1}'s checkpoint against all_iterN,
    # the final model is iter_N's. It only names the outputs' keys and notes. The default 3 is the
    # optional refinement's REFINEMENT_OUTER_ITERS.
    n = int(OmegaConf.select(cfg, "enc.iteration", default=3))
    if n < 2:
        sys.exit(f"FATAL: enc.iteration={n}: the final-model encode needs a run with >= 2 outer iterations")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        if not bool(OmegaConf.select(cfg, "enc.allow_cpu", default=False)):
            sys.exit(f"FATAL: no CUDA device -- the anchor (bitwise vs the GPU-encoded all_iter{n}) cannot hold on CPU"
                     " (pass +enc.allow_cpu=true for a run that was itself encoded on a CPU)")
        print(f"device: {device} (enc.allow_cpu); anchor tolerance {ANCHOR_TOL}")
    else:
        print(f"device: {device} ({torch.cuda.get_device_name(0)}); anchor tolerance {ANCHOR_TOL}")
    e = cfg.enc
    for p in (e.out_h5ad, e.anchor_out_h5ad):
        if os.path.exists(p):
            sys.exit(f"FATAL: {p} exists -- refusing to overwrite")
    adata = load_and_filter_data(cfg)
    model, src, backbone = build_model(cfg, adata, device)
    print(f"backbone={backbone}; encode source: {'counts layer' if backbone == 'nb_vae' else '.X'}")

    ref = ad.read_h5ad(e.anchor_latent)
    idx = adata.obs_names.get_indexer(ref.obs_names)
    if (idx < 0).any():
        raise SystemExit(f"FATAL: {(idx < 0).sum()} latent cells not in the data")
    if len(idx) != adata.n_obs:   # output = all_iterN's cells either way (aligned by name)
        print(f"WARNING: all_iter{n} has {len(idx)} cells, the filtered data {adata.n_obs}")
    print(f"ref latent {ref.shape}; data {adata.shape}; aligned {len(idx)} cells")
    Zref = np.asarray(ref.X, dtype=np.float64)
    res = {"anchor_tolerance": ANCHOR_TOL}

    Za = encode(model, e.anchor_ckpt, src, device)[idx]
    res[f"anchor_iter{n - 1}_finetuned"] = ra = stats(Za, Zref, e.anchor_ckpt, n)
    print(f"anchor_iter{n - 1}_finetuned", json.dumps(ra, indent=1))
    write_like(ref, Za, e.anchor_out_h5ad, f"re-encode of {e.anchor_ckpt} with gpae _encode_batched (anchor for all_iter{n})")
    ok = ra[f"max_abs_diff_vs_all_iter{n}"] <= ANCHOR_TOL
    res["anchor_pass"] = bool(ok)
    if not ok:
        with open(e.out_h5ad.replace(".h5ad", "_encode_anchor.json"), "w") as fh:
            json.dump(res, fh, indent=1)
        print(f"ANCHOR FAILED: max|dZ| {ra[f'max_abs_diff_vs_all_iter{n}']} > {ANCHOR_TOL} -- final model NOT encoded")
        sys.exit(3)

    Zn = encode(model, e.new_ckpt, src, device)[idx]
    res[f"final_iter{n}_finetuned"] = rn = stats(Zn, Zref, e.new_ckpt, n)
    print(f"final_iter{n}_finetuned", json.dumps(rn, indent=1))
    with open(e.out_h5ad.replace(".h5ad", "_encode_anchor.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    write_like(ref, Zn, e.out_h5ad,
               f"encode of {e.new_ckpt} (after continuation {n} = the final model)")


if __name__ == "__main__":
    main()
