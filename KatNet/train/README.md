# KatNet training and inference

This package owns the mature learnable CF4 Hilbert-window trainer and the
optional learnable CF1 derivative module. Reconstruction layers remain in
`KatNet.layers`; image-domain network experiments remain outside this package.

## Commands

Run from the repository root in your existing training environment:

```powershell
python -m KatNet.train.train --config configs/cfg_train_infer/01_train.yaml
python -m KatNet.train.train --config configs/cfg_train_infer/02_infer.yaml
```

Training and evaluation use the same `train.py` entry point. Evaluation is
selected by `training.evaluate_only: true`, not by a separate inference script.
Your data paths, checkpoint paths, output directories, component switches,
slice ranges, and other YAML options retain their existing meanings. Only the
command comments in these two example YAMLs were updated; other YAML files
were not modified. To migrate other runs, change their command to
`python -m KatNet.train.train --config <your.yaml>`.

## Modules

- `train.py`: training, validation, checkpoint resume, and evaluation.
- `learnable_hilbert_window.py`: learnable CF4 frequency response.
- `cf1_learnable.py`: optional learnable CF1 derivative kernel; both residual
  parameterizations remain supported.
- `filter_adapter_common.py`: shared reconstruction, loss, export, and plotting
  helpers.
- `losses/`: filter regularization, NNPS, ROI spectral, and phantom task losses
  required by the trainer and its existing options.
- `plateau_scheduler.py`, `validation_schedule.py`: learning-rate and validation
  scheduling.
- `slice_selection.py`: inclusive, one-based slice ranges and resume bounds.
- `epoch_loss_plot.py`: epoch-level loss plots.
- `inference_resources.py`: inference timing and GPU-memory reports.
- `plot_learned_components.py`: checkpoint CF1-kernel and learned-window plots.
- `plot_training_loss_trends.py`: interval-averaged training losses and validation
  loss curves.
- `plot_window.py`: interactive Plotly HTML and static fixed-window comparisons.

## Training-analysis plots

```powershell
python -m KatNet.train.plot_learned_components --config KatNet/train/plot_learned_components.example.yaml
python -m KatNet.train.plot_training_loss_trends path/to/training_history.json --interval 100
python -m KatNet.train.plot_training_loss_trends path/to/validation_history.json --split validation
python -m KatNet.train.plot_window --groups all --output outputs/katnet/analysis/all_windows.html
```

The learned-components example YAML moved alongside its script. Its relative
checkpoint and figure-output paths were adjusted to keep pointing to the same
locations as before. Your other plotting YAMLs can still be passed with
`--config`; relative paths are still resolved against the YAML location.
Filter-only checkpoints still produce a learned-window figure without requiring
CF1 parameters. Plot options and appearance are unchanged.

The window-comparison script now defaults to
`outputs/katnet/analysis/frequency_windows.html`; `--output` can override it.
Interactive HTML output requires Plotly. No compatibility files remain at the
three former `adapt_filter.plot_*` paths.

The package uses the existing KatNet readers, geometry, reconstruction layers,
and bundled `Eagle_Loss` option. It does not import RED-CNN, KatUNet, or the
experimental end-to-end trainer.

## Existing experiments and checkpoints

The former `adapt_filter` training/component compatibility files have been
removed. Experimental scripts and plotting utilities now import the shared
code directly from `KatNet.train`. Update external Python imports likewise;
the former `python -m adapt_filter.train_filter_adapter` command is no longer
available. Use the new commands above. Other YAML files were not rewritten.

Checkpoint keys, CF1 parameterization metadata, optimizer/scheduler state,
output filenames, and reconstruction behavior have not changed. Existing
trainer checkpoints store state dictionaries and require no conversion.
Custom files that pickle entire Python model objects under the removed
`adapt_filter` class paths are not supported by this cleanup; load them with
the old code and export state dictionaries first. Logger names now follow
`KatNet.train.*`.
