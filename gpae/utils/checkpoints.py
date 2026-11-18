"""Finding a trained checkpoint on disk.

Kept out of the training modules so it imports no torch -- which is what lets it be
tested without a GPU stack installed.
"""

import os


def find_checkpoint(base_output_dir, run, explicit=None):
    """Locate a trained AE checkpoint. Returns (path, what_wrote_it).

    The trainers write different layouts. Searched in this order:

      gpAE train        <base>/probe_loop_<run>/stats/iter_<N>/finetuned_model.pt
                        <base>/probe_loop_<run>/stats/iter_<N>/ae_model.pt
      train_unweighted  <base>/ae_model_unweighted.pt
      single-AE layout  <base>/run_<run>/cache/model.pt (the best eval-loss checkpoint)

    Within the pipeline layout the highest iter_<N> wins, and the fine-tuned checkpoint
    is preferred over the pre-continuation one. `gpAE train --unweighted` writes to
    <paths.root_dir>/results/<task_name>/unweighted_ae/ unless unweighted.output_dir says
    otherwise, which is not <base>, so pass an unweighted run's checkpoint explicitly.
    """
    if explicit:
        if not os.path.exists(explicit):
            raise FileNotFoundError(f"checkpoint={explicit} does not exist")
        return explicit, "explicit checkpoint="

    searched = []

    stats = os.path.join(base_output_dir, f"probe_loop_{run}", "stats")
    searched.append(os.path.join(stats, "iter_*", "{finetuned,ae}_model.pt"))
    if os.path.isdir(stats):
        iters = sorted(
            (int(d.split("_")[1]), os.path.join(stats, d))
            for d in os.listdir(stats)
            if d.startswith("iter_") and d.split("_")[-1].isdigit()
        )
        for _, d in reversed(iters):
            for fname in ("finetuned_model.pt", "ae_model.pt"):
                p = os.path.join(d, fname)
                if os.path.exists(p):
                    return p, "gpAE train"

    for p, who in (
        (os.path.join(base_output_dir, "ae_model_unweighted.pt"), "train_unweighted.py"),
        (os.path.join(base_output_dir, f"run_{run}", "cache", "model.pt"), "legacy single-AE trainer"),
    ):
        searched.append(p)
        if os.path.exists(p):
            return p, who

    raise FileNotFoundError(
        "No AE checkpoint found. Looked for:\n  " + "\n  ".join(searched)
        + "\n\nPass one explicitly:  gpAE encode --experiment <name> --checkpoint <path.pt>"
    )
