# gpAE: gene-prioritized autoencoder

[![PyPI](https://img.shields.io/pypi/v/gpae.svg)](https://pypi.org/project/gpae/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/ratschlab/gpAE/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-10.64898%2F2026.12.09.772780-b31b1b.svg)](https://doi.org/10.64898/2026.12.09.772780)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25022427-1682d4.svg)](https://doi.org/10.5281/zenodo.25022427)

**Authors**: Florian Hugi, Julius von Kügelgen, Yannik Collenberg, Antoine Argante,
Randall J. Platt, Gunnar Rätsch and Tanmay Tanna

gpAE learns a latent representation of a single-cell CRISPR screen (Perturb-seq, in vivo or in
vitro) that keeps the signal of the perturbations. It weights the autoencoder's reconstruction
loss toward the genes that respond to the perturbations, and gives every cell a
pseudo-posterior of carrying its perturbation's response.

![The gpAE model](https://raw.githubusercontent.com/ratschlab/gpAE/main/docs/gpae_schematic.png)

*gpAE (Fig. 3a of the [paper](https://doi.org/10.64898/2026.12.09.772780)). Welch tests of the guide-labeled cells against the controls, with
cells optionally weighted by their guide counts, set the gene weights of the reconstruction loss
of a shared encoder–decoder. After training, one nnNU classifier per perturbation in the latent
space gives each cell a pseudo-posterior. The pseudo-posteriors weight the gene-level Welch tests
(gpAE–Welch) and, optionally, the re-estimation of the gene weights (refinement). Dashed arrows
mark optional steps.*

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Input](#input)
- [How it works](#how-it-works)
  - [Training](#training)
  - [Backbones and baselines](#backbones-and-baselines)
  - [Terms](#terms)
- [Options and defaults](#options-and-defaults)
  - [Data](#data)
  - [Model and training](#model-and-training)
  - [Settings derived from the data](#settings-derived-from-the-data)
  - [Fixed settings](#fixed-settings)
  - [Train and test splits](#train-and-test-splits)
- [Outputs](#outputs)
- [Other commands](#other-commands)
  - [Baselines](#baselines)
  - [Optional refinement](#optional-refinement)
  - [Decoding an edited embedding](#decoding-an-edited-embedding)
  - [Encode and reconstruct](#encode-and-reconstruct)
- [Tests](#tests)
- [Citation](#citation)
- [License](#license)

## Installation

gpAE needs Python 3.10 or later. Install it from PyPI:

```bash
pip install gpae
```

Its configs and training scripts ship inside the package, so the `gpAE` command runs from any
directory. pip installs the default PyTorch build for your system. For the CPU-only build or a
specific CUDA version, install PyTorch first, as shown on the
[PyTorch website](https://pytorch.org/get-started/locally/).

To run the tests or work on the code, install it from a clone of this repository:

```bash
git clone https://github.com/ratschlab/gpAE.git
cd gpAE
pip install -e ".[dev]"     # the gpAE command and Python package, plus pytest and ruff
```

To get the exact versions gpAE was tested with, use the conda environment in the clone instead:

```bash
conda env create -f environment.yml
conda activate gpae
```

Training uses a CUDA GPU when one is available. On GPUs with bfloat16 support (compute capability
8.0 or higher) it trains in bfloat16 mixed precision. The CPU works for small data only.

## Quick start

```bash
# 1. Derive the settings from your data and write ./conf/experiment/my_experiment.yaml
gpAE init --h5ad /path/to/data.h5ad \
    --cell-type-column cell_type --perturbation-column perturbation \
    --guide-column perturbation --control-condition control \
    --cell-types TypeA TypeB TypeC --name my_experiment

# 2. Train (gpAE-CRPS by default; add --backbone nb_vae to step 1 for gpAE-NB)
gpAE train --experiment my_experiment

# 3. Optional: decode the latent, or an edited copy of it, back to expression
RUN=results/my_experiment/probe_loop_1/stats/iter_1
gpAE decode --latent $RUN/encoded_cells_my_experiment__all_iter1.h5ad \
    --config conf/experiment/my_experiment.yaml \
    --checkpoint $RUN/finetuned_model.pt --out decoded.h5ad
```

- `gpAE init` reads only `.obs` and the number of genes, derives the settings from the data and
  prints them. Review the generated config before training.
- `gpAE train --experiment my_experiment --print-config` prints the config a run would use,
  without training.
- Run `gpAE train` from the directory that holds `conf/`. Outputs go under that directory unless
  you set the environment variable `GPAE_ROOT` or pass `paths.root_dir=/some/path`.
- Training writes the latent of every cell, so no separate encoding step is needed.
- `gpAE info` checks the environment and the GPU.

## Input

One `.h5ad` file with:

| what | where | needed |
|---|---|---|
| log-normalized expression | `.X`, counts normalized to 10,000 per cell, then `log1p` | always |
| cell type | an `.obs` column (`--cell-type-column`) | always |
| perturbation, with a control label | an `.obs` column (`--perturbation-column`). Control cells carry the label `--control-condition`. | always |
| guide label | an `.obs` column (`--guide-column`, default `guide_id`). Without per-guide labels, pass the perturbation column. | always |
| library size | an `.obs` column of total UMI counts per cell (`--lib-size-column`, default `num_rna_umi`). If it is missing, `ncounts`, `n_counts` or `total_counts` is used, then the row sums of `.layers['counts']`. | gpAE-CRPS, unless `--no-lib-size-conditioning` |
| raw counts | `.layers['counts']`, integers | gpAE-NB |
| guide score | an `.obs` column (`--u-column`, default `umi_rank_z`) | optional |
| train/test split | `.obs['train_split']` | optional ([below](#train-and-test-splits)) |

Only (cell type, perturbation) pairs with at least 76 cells are kept (`--min-cells`). Control
cells are always kept.

**The guide score** u is the rank of a cell's guide UMI count within a group of cells
(`pert_col`, by default the perturbation), z-scored. Before training, it weights each
guide-labeled cell in the Welch tests that set the gene weights, by `sigmoid((u − median) / sd)`.
Derive it once from your per-cell guide UMI counts:

```python
from gpae.utils.preprocessing import add_umi_rank_z
adata.obs["umi_rank_z"] = add_umi_rank_z(adata, pert_col="perturbation", umi_col="guide_umi_count")
```

Without the column, every guide-labeled cell gets the same weight. That is fine as long as the
guide prior is off (`--clf-tau 0`, the default).

## How it works

### Training

gpAE trains on all (cell type, perturbation) pairs at once:

1. **Welch tests.** Each gene is tested between the pair's guide-labeled cells and its cell
   type's control cells. Each guide-labeled cell is weighted by its guide score, or all equally.
2. **Gene weights.** Each gene's p-value becomes a reconstruction weight through a Hill function,
   `w = 1 + (W_max − 1) · λ^n / (K_p^n + λ^n)`, with λ = −log10 p, K_p = −log10(α_gene / G) and
   G the number of genes. A pair's total excess weight is capped at C · (W_max − 1).
3. **Aggregation.** Each gene keeps its largest weight over all pairs, and that one weight vector
   weights the reconstruction loss of every cell.
4. **Oversampling.** The mini-batch sampler oversamples each pair 1 to 5 times, by the rank of a
   specificity score (its total excess weight times the Gini coefficient of its weights). Pairs
   with a few strongly weighted genes are therefore seen more often. Control cells are not
   oversampled.
5. **The autoencoder** trains with these weights for the whole training budget, then encodes
   every cell.
6. **Classifiers on the latent.** One non-negative negative-unlabeled (nnNU) classifier per pair,
   all trained together, gives each cell an out-of-fold pseudo-posterior: a score of the evidence
   that the cell carries its pair's response. By default the score is derived from expression
   alone and reflects the part of the response that is visible in the latent space. It is not a
   calibrated probability. The pseudo-posteriors are saved with the latent and weight both arms of a second
   set of Welch tests, gpAE–Welch, a differential-expression test of each pair. They can also
   weight cells in other analyses, for example other differential-expression tests or trajectory
   models.

The method assumes that control cells are unperturbed, and that guide-labeled cells are a mix
of perturbed cells and cells that resemble controls.

### Backbones and baselines

- **gpAE-CRPS** (`--backbone hurdle_crps`, the default) models `.X` with a two-headed decoder: a
  Bernoulli zero gate and a piecewise-linear quantile head (33 quantile levels) for the positive
  part. It trains with the continuous ranked probability score (CRPS) and is conditioned on
  library size.
- **gpAE-NB** (`--backbone nb_vae`) is a negative-binomial variational autoencoder on raw counts,
  built on scvi-tools' VAE module, with the observed library size.
- **Unweighted ablation** (`gpAE train --unweighted`): the same model without gene weights or
  classifiers. It shows what the weighting contributes.
- **MSE-AE** (`--backbone mse`, `gpAE train --mse`): one plain autoencoder with a mean squared
  error head.

### Terms

| term | meaning | config key |
|---|---|---|
| pseudo-posterior | a cell's out-of-fold score of the evidence that it carries its pair's response | `obs['posterior']` in the latent |
| gpAE–Welch | Welch tests with both arms weighted by the pseudo-posteriors | `meanstd_r_oof_train_*.csv` |
| guide score u | the z-scored rank of a cell's guide UMI count within a group of cells (`pert_col`, by default the perturbation) | `umi_rank_z` |
| W_max | the largest gene weight | `probe.mask_weight` |
| α_gene | the significance level that sets the Hill midpoint K_p | `probe.bonferroni_alpha_u`, `_r` |
| C | the per-pair weight cap | `probe.cap_per_category` |
| T0, Tc | the initial and continuation step counts of the training schedule | `init_ae_iters`, `cont_ae_iters` |
| τ | the scale of the optional guide prior on the classifier logits | `probe.clf_tau` |

## Options and defaults

`gpAE init` writes every setting into the experiment config. Flags given explicitly override
the defaults below and are named in the config's header.

### Data

| `gpAE init` flag | default | meaning |
|---|---|---|
| `--h5ad` | required | the input file |
| `--cell-type-column` | required | `.obs` column with the cell types |
| `--perturbation-column` | required | `.obs` column with the perturbation labels |
| `--control-condition` | required | the label of control cells |
| `--cell-types` | required | the cell types to model |
| `--guide-column` | `guide_id` | `.obs` column with the guide labels |
| `--u-column` | `umi_rank_z` | `.obs` column with the guide score |
| `--lib-size-column` | `num_rna_umi` | `.obs` column with library sizes |
| `--no-lib-size-conditioning` | conditioning on | turn off gpAE-CRPS's library-size conditioning |
| `--min-cells` | 76 | the fewest cells a (cell type, perturbation) pair needs |
| `--use-all-as-train` | `auto` (true) | train on every cell, whatever `train_split` says |
| `--name` | `auto_experiment` | the experiment name |
| `--output-dir` | `conf/experiment/` | where the config is written |

### Model and training

| `gpAE init` flag | default | meaning |
|---|---|---|
| `--backbone` | `hurdle_crps` | `hurdle_crps` (gpAE-CRPS), `nb_vae` (gpAE-NB) or `mse` (MSE-AE) |
| `--batch-size` | 512 | mini-batch size |
| `--budget-rule` | `taper` | how the training budget scales with dataset size ([below](#settings-derived-from-the-data)) |
| `--budget-scale` | 1.0 | multiplies the training budget |
| `--budget-taper-n` | 187,500 | the number of cells above which the budget per cell shrinks |
| `--init-ae-iters`, `--cont-ae-iters` | derived | T0 and Tc. Training runs T0 + 3 · Tc steps. |
| `--unweighted-iters` | T0 + 3 · Tc | training steps of the unweighted and MSE-AE baselines |
| `--cap-rule`, `--cap-fixed` | `fixed`, 100 | the per-pair weight cap C |
| `--clf-tau` | 0 (off) | τ of the optional guide prior, which adds τ · u to the classifier logits |
| `--refinement` | `off` | the optional refinement ([below](#optional-refinement)) |
| `--recipe` | `default` | the preset that sets these defaults. `legacy` is an earlier preset: cap 50 (15 above 500 perturbations per cell type), refinement on, at least 75 cells per pair. |

`gpAE train` takes `--experiment`, `--seed` (default 42), `--run`, `--unweighted`, `--mse` and
`--print-config`, plus any Hydra override such as `probe.clf_iters=5000`.

### Settings derived from the data

`gpAE init` computes these from the cells, perturbations and genes that pass the filters.

| setting | rule |
|---|---|
| training budget | One budget B is E = min(round(8,000,000 / N), 400) epochs over the N cells, counted in steps of the batch size. Tc = s · B with s = clip(√(187,500 / N), 0.5, 1), T0 = 0.375 · Tc, and training runs T0 + 3 · Tc steps. Step counts are rounded to 1,000. |
| α_gene | min(0.05, 1 / N_pert), with N_pert the number of tested perturbations per cell type |
| Hill coefficient n | round(4 + log10 N_pairs), between 4 and 12 |
| variance moderation of the Welch tests | an s0 constant at the 5th percentile of the standard errors when the median pair has fewer than 200 cells, otherwise none |
| KL weight (gpAE-NB) | min(1, max(0.02, 20,000 / N)), warmed up over the first 30% of T0 |

### Fixed settings

| config key | value | meaning |
|---|---|---|
| `model.latent_dim` | 50 | latent dimensions |
| `probe.mask_weight` | 1000 | W_max |
| `train_params.quantile_depth` | 5 | 33 quantile levels (gpAE-CRPS) |
| `model.beta` | 0.01 | weight of gpAE-CRPS's L2 penalty on the latent |
| `probe.init_pi`, `probe.ctrl_mean_r_threshold` | 0.9, 0.15 | the classifiers' class prior starts at 0.9 and drops in steps of 0.05 until the mean pseudo-posterior of held-out control cells is at most 0.15 |
| `probe.oof_k_folds` | 3 | folds of the out-of-fold scoring |
| `probe.clf_iters`, `probe.lr`, `probe.weight_decay` | 7000, 1e-4, 5e-4 | classifier training |
| `probe.hidden`, `probe.dropout` | [16], 0.5 | classifier architecture |
| `probe.ctrl_weight_mode` | `r_matched` | gpAE–Welch weights the control cells by their pseudo-posteriors too |
| `probe.clf_input_scale` | 0.03 | gpAE-NB only: the latent is rescaled to a mean s.d. of 0.03 per dimension before the classifiers |

### Train and test splits

A `train_split` column in `.obs` is used when `--use-all-as-train false` is given:

| value | what happens |
|---|---|
| `train` | used for everything: gene weights, the autoencoder, the classifiers |
| `val` | validation during autoencoder training only |
| anything else | held out of every fitting step, encoded at the end, with no pseudo-posterior |

By default (`--use-all-as-train auto`) every cell trains, and `gpAE init` says so if the file
has a split.

## Outputs

`gpAE train --experiment my_experiment` writes to
`results/my_experiment/probe_loop_1/stats/iter_1/`:

| file | contents |
|---|---|
| `encoded_cells_my_experiment__all_iter1.h5ad` | **the latent**: cells × 50 dimensions, with each cell's pseudo-posterior in `.obs['posterior']` |
| `finetuned_model.pt` | the trained model, read by `gpAE encode`, `decode` and `reconstruct` |
| `recon_weights_u.npy` | the per-gene weights the model trained with |
| `meanstd_u_<cell type>__<perturbation>.csv` | per pair, the Welch tests behind those weights |
| `meanstd_r_oof_train_<cell type>__<perturbation>.csv` | per pair, **gpAE–Welch** (`gene, delta, t, df, pval, qval, n_pos_eff, n_ctrl`) |
| `gene_weights_u*`, `gene_weights_r_oof_train*` | the Hill weights per pair and gene |
| `encoded_cells_my_experiment__all_u_init.h5ad` | the latent before the classifiers ran |
| `cache/` | checkpoints kept during training |

`results/my_experiment/probe_loop_1/stats/ctpert_cell_filter.txt` lists every pair with its cell
count and whether it was kept.

| command | writes |
|---|---|
| `gpAE train --unweighted` | `results/<name>/unweighted_ae/`: the model and `encoded_cells_<name>_unweighted.h5ad` |
| `gpAE train --mse` | `results/<name>/run_<run>/`: `latent_embeddings.h5ad` and the checkpoints |
| `gpAE decode` | the `--out` file, expression in the log1p-CP10K space of `.X` |
| `gpAE reconstruct` | `results/reconstructions/<name>/reconstructed_<name>_<stage>.h5ad` |
| `gpAE encode` | the latent and a reconstruction of every cell, next to the data file |
| `gpAE encode-final` | the final model's latent, next to the stored latent |

Weights & Biases logs offline under `results/<name>/wandb/`. Upload with `wandb sync`, or turn
it off with `logger.wandb_config.mode=disabled`.

## Other commands

### Baselines

```bash
gpAE train --unweighted --experiment my_experiment   # same config, no gene weights or classifiers
gpAE init ... --backbone mse --name my_mse
gpAE train --mse --experiment my_mse                 # MSE-AE
```

Both baselines train for T0 + 3 · Tc steps, the same as gpAE. MSE-AE has no library-size
conditioning, and its latent comes from the checkpoint with the lowest evaluation loss.

### Optional refinement

`gpAE init --refinement on` trains for T0 steps and then refines in rounds. Each round
re-estimates the gene weights and sampling boosts from the pseudo-posteriors and continues
training for Tc steps. `probe.max_outer_iters` sets the number of rounds (default 3). Such a run
encodes the start of each round but never its final model.
`gpAE encode-final --experiment <name>` encodes it. It first re-encodes the previous model and
checks that this reproduces the stored latent exactly, and it writes nothing if the check fails.

### Decoding an edited embedding

`gpAE decode` turns a latent back into expression. The latent can be one you changed: a shifted
dimension, an interpolation between two states, or the output of a trajectory model, as long as
it keeps the shape and column order. In Python:

```python
import os, yaml, torch, anndata as ad
from gpae.utils.loading import load_model

cfg  = yaml.safe_load(open("conf/experiment/my_experiment.yaml"))
data = ad.read_h5ad(os.path.join(cfg["data"]["processed_dir"], cfg["data"]["processed_file_name"]),
                    backed="r")
run  = "results/my_experiment/probe_loop_1/stats/iter_1"
lat  = ad.read_h5ad(f"{run}/encoded_cells_my_experiment__all_iter1.h5ad")
model, ckpt = load_model(f"{run}/finetuned_model.pt", cfg, n_genes=data.n_vars)

z = torch.tensor(lat.X)
z[mask] += delta                                   # your edit

x = model.decode(z, log_lib=torch.zeros(len(z)), recon_strategy="median")   # gpAE-CRPS
x = model.decode(z)                                                          # gpAE-NB
```

gpAE-CRPS decodes deterministically with `recon_strategy="median"` and its default
`zero_gate="expected"`. Its library size is standardized, so zeros mean an average cell. For
gpAE-NB the library size cancels in the normalization to 10,000 counts per cell, and
`decode(z)` returns expression in the space of `.X`.

### Encode and reconstruct

- `gpAE encode --experiment <name>` re-encodes a run's cells with its checkpoint, or with
  `--checkpoint <file.pt>`.
- `gpAE reconstruct --experiment <name>` reconstructs expression from a run's checkpoints.
  `--recon-strategy sample` draws one predictive sample per cell, which is what
  reconstruction-fidelity metrics need. For gpAE-NB, `--sample-latent` also samples the latent.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests train tiny models on synthetic screens on the CPU. GitHub runs them on every push, on
Python 3.10 and 3.12 and with the versions of `environment.yml`.

## Citation

If you use gpAE, please cite:

> Hugi, F. et al. *Perturbation-specific gene prioritization improves effect detection and
> representation learning for heterogeneous CRISPR screens.* bioRxiv (2026).
> https://doi.org/10.64898/2026.12.09.772780

[`CITATION.cff`](https://github.com/ratschlab/gpAE/blob/main/CITATION.cff) has the entry in machine-readable form.

## License

MIT, see [LICENSE](https://github.com/ratschlab/gpAE/blob/main/LICENSE).
