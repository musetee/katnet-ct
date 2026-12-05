"""Network-independent utilities shared by adaptive-filter trainers."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import pdb
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from KatNet.layers.cf1 import DifferentiableCF1Curve
from KatNet.layers.cf345 import CF345MergedModule
from KatNet.layers.frequency_windows import _build_frequency_window
from KatNet.layers.backprojection import KatsevichBackprojectionGPU
from KatNet.layers.weighting import _build_td_mask, _build_wk_index_map
from KatNet.io import _save_dicom_volume

from .learnable_hilbert_window import LearnableHilbertWindow, second_order_curvature
from .slice_selection import validate_slice_range
from .losses.roi_spectral_loss import build_roi_spectral_loss, summarize_roi_history

logger = logging.getLogger(__name__)

DISPLAYED_FILTER_WINDOW = (
    "none", "hann", "hamming", "shepp-logan", "blackman", "nuttall",)

FILTER_TRAINING_DEFAULTS: dict[str, Any] = {
    "output_dir": "outputs/train_filter_adapter",
    "gpu_id": 0,
    "epochs": 5,
    "resume_from": None,
    "initialize_from": None,
    "evaluate_only": False,
    "train_filter": True,
    "lr": 1.0e-4,
    "optimizer": "adamw",
    "weight_decay": 0.0,
    "gradient_clip": 1.0,
    "checkpoint_interval": 1,
    "diagnostic_interval": 1,
    "diagnostic_cases": "training_cases",
    "stream_filtering": False,
    "save_epoch_zero_diagnostics": True,
    "shuffle": True,
    "seed": 1339,
    "filter_name": "none",
    "geometry_config": None,
    "detector_mode": None,
    "cf5_col_chunk": 128,
    "cf_batch_size": 256,
    "z_chunk_size": 4,
    "backproject_lambda_chunk_size": 4,
    "lambda_range_method": "pi_line",
    "projection_downsample_factor": 1,
    "hu_calibration": True,
    "manual_calibration": False,
    "reverse_projection_order": True,
    "n_freq_knots": 32,
    "max_gain_change": 0.5,
    "preserve_low_frequency_knots": 0,
    "adaptation_strength": 1.0,
    "plot_window": True,
    "filter_loss_samples": 1025,
    "use_mse": True,
    "use_l1": False,
    "use_ssim": True,
    "use_eagle": False,
    "lambda_mse": 1.0,
    "lambda_l1": 1.0,
    "lambda_ssim": 1.0,
    "lambda_eagle": 1.0,
    "lambda_curvature": 0.0,
    "eagle_patch_size": 3,
    "eagle_cutoff": 0.5,
    "use_reg_loss": False,
    "lambda_reg": 0.01,
    "reg_loss": None,
    "loss_hu_min": None,
    "loss_hu_max": None,
    "ssim_data_range": 2000.0,
}


def update_early_stopping(
    validation_loss: float,
    best_loss: float,
    checks_without_improvement: int,
    min_delta: float,
) -> tuple[float, int, bool]:
    """Update minimization-based validation early-stopping state."""
    value = float(validation_loss)
    if not math.isfinite(value):
        raise RuntimeError(f"Validation loss is nonfinite: {value}")
    if value < float(best_loss) - float(min_delta):
        return value, 0, True
    return float(best_loss), int(checks_without_improvement) + 1, False


def early_stopping_state(
    history: list[dict[str, Any]], min_delta: float
) -> tuple[float, int, int | None]:
    """Rebuild filter-only early-stopping state from validation records."""
    best_loss = math.inf
    checks_without_improvement = 0
    best_epoch = None
    for record in history:
        if record.get("split") != "validation" or "loss" not in record:
            continue
        best_loss, checks_without_improvement, improved = update_early_stopping(
            record["loss"], best_loss, checks_without_improvement, min_delta
        )
        if improved:
            best_epoch = int(record["epoch"])
    return best_loss, checks_without_improvement, best_epoch


def filter_response_change(
    previous: torch.Tensor, current: torch.Tensor, eps: float = 1.0e-12
) -> dict[str, float]:
    """Quantify the effective dense-response update between two epochs."""
    difference = current - previous
    return {
        "relative_l2_change": float(
            difference.norm() / previous.norm().clamp_min(eps)
        ),
        "max_abs_change": float(difference.abs().max()),
        "mean_abs_change": float(difference.abs().mean()),
    }


def filter_change_below_thresholds(
    record: dict[str, Any], args: argparse.Namespace
) -> bool:
    """Evaluate one filter update using the configured convergence thresholds."""
    return bool(
        int(record["epoch"]) >= args.filter_convergence_min_epochs
        and float(record["relative_l2_change"])
        <= args.filter_convergence_relative_l2_threshold
        and float(record["max_abs_change"])
        <= args.filter_convergence_max_abs_threshold
    )


def filter_convergence_streak(
    records: list[dict[str, Any]], args: argparse.Namespace
) -> int:
    """Return the trailing qualifying convergence streak."""
    streak = 0
    for record in records:
        streak = streak + 1 if filter_change_below_thresholds(record, args) else 0
    return streak


def save_filter_convergence_history(
    records: list[dict[str, Any]], output_dir: Path, args: argparse.Namespace
) -> None:
    """Write filter-response convergence values and a log-scale plot."""
    (output_dir / "filter_convergence_history.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )
    if not records:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [record["epoch"] for record in records]
    relative = [max(record["relative_l2_change"], 1.0e-16) for record in records]
    maximum = [max(record["max_abs_change"], 1.0e-16) for record in records]
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.semilogy(epochs, relative, marker="o", label="relative L2 change")
    axis.semilogy(epochs, maximum, marker="o", label="maximum absolute change")
    axis.axhline(
        args.filter_convergence_relative_l2_threshold,
        color="C0", linestyle="--", alpha=0.7,
        label="relative L2 threshold",
    )
    axis.axhline(
        args.filter_convergence_max_abs_threshold,
        color="C1", linestyle="--", alpha=0.7,
        label="maximum-change threshold",
    )
    converged_epochs = [record["epoch"] for record in records if record["converged"]]
    if converged_epochs:
        axis.axvline(
            converged_epochs[0], color="black", linestyle=":", alpha=0.8,
            label="filter converged",
        )
    axis.set(
        xlabel="Epoch",
        ylabel="Dense-response change",
        title="Learnable filter convergence",
    )
    axis.grid(True, which="both", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "filter_convergence.png", dpi=200)
    plt.close(fig)


def normalize_training_cases(
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate and normalize shared training and validation case mappings."""
    raw_cases = config.get("cases", [])
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("YAML 'cases' must be a non-empty list")
    cases = []
    for index, raw_case in enumerate(raw_cases, 1):
        if not isinstance(raw_case, dict):
            raise TypeError(f"Training case {index} must be a mapping")
        case = {str(key).replace("-", "_"): value for key, value in raw_case.items()}
        missing = {"patient_id", "proj", "target_img"} - set(case)
        if missing:
            raise ValueError(
                f"Training case {index} is missing: {', '.join(sorted(missing))}"
            )
        validate_slice_range(case)
        cases.append(case)

    validation_cases = config.get("validation_cases", [])
    if not isinstance(validation_cases, list):
        raise ValueError("validation_cases must be a list")
    training_ids = {str(case["patient_id"]).strip() for case in cases}
    validation_ids: set[str] = set()
    for index, raw_case in enumerate(validation_cases, 1):
        if not isinstance(raw_case, dict):
            raise TypeError(f"Validation case {index} must be a mapping")
        case = {str(key).replace("-", "_"): value for key, value in raw_case.items()}
        missing = {"patient_id", "proj", "target_img"} - set(case)
        if missing:
            raise ValueError(
                f"Validation case {index} is missing: {', '.join(sorted(missing))}"
            )
        case_id = str(case["patient_id"]).strip()
        if case_id in training_ids or case_id in validation_ids:
            raise ValueError(
                "Validation patient IDs must be unique and separate from training cases"
            )
        validation_ids.add(case_id)
        validate_slice_range(case)
        if "slice_indices" in case:
            indices = case["slice_indices"]
            if (
                not isinstance(indices, list)
                or not indices
                or any(
                    isinstance(value, bool) or not isinstance(value, int) or value < 0
                    for value in indices
                )
                or len(indices) != len(set(indices))
            ):
                raise ValueError(
                    "Validation slice_indices must be distinct nonnegative global "
                    "slice indices"
                )
        validation_cases[index - 1] = case
    return cases, validation_cases


def validate_filter_training_args(
    args: argparse.Namespace, *, require_image_loss: bool = True
) -> None:
    """Validate settings shared by filter-only and end-to-end trainers."""
    _build_roi_regularizer(args)
    if args.use_reg_loss and (
        not math.isfinite(args.lambda_reg) or args.lambda_reg < 0
    ):
        raise ValueError("lambda_reg must be finite and nonnegative")
    for name in (
        "epochs",
        "cf5_col_chunk",
        "cf_batch_size",
        "z_chunk_size",
        "backproject_lambda_chunk_size",
        "projection_downsample_factor",
        "checkpoint_interval",
        "diagnostic_interval",
    ):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"{name} must be positive")
    if (
        args.loss_hu_min is not None
        and args.loss_hu_max is not None
        and args.loss_hu_max <= args.loss_hu_min
    ):
        raise ValueError("loss_hu_max must be greater than loss_hu_min")
    if not isinstance(args.hu_calibration, bool):
        raise ValueError("hu_calibration must be true or false")
    weights = (
        args.lr,
        args.lambda_mse,
        args.lambda_l1,
        args.lambda_ssim,
        args.lambda_eagle,
        args.lambda_curvature,
    )
    #pdb.set_trace()
    if min(weights) < 0:
        raise ValueError("lr and loss weights, including lambda_curvature, must be nonnegative")
    if not math.isfinite(args.lambda_curvature):
        raise ValueError("lambda_curvature must be finite and nonnegative")
    if args.filter_loss_samples < 3:
        raise ValueError("filter_loss_samples must be at least three")
    if (
        isinstance(args.eagle_patch_size, bool)
        or not isinstance(args.eagle_patch_size, int)
        or args.eagle_patch_size < 1
    ):
        raise ValueError("eagle_patch_size must be a positive integer")
    if not math.isfinite(args.eagle_cutoff) or args.eagle_cutoff < 0:
        raise ValueError("eagle_cutoff must be finite and nonnegative")
    if args.optimizer not in {"adam", "adamw"}:
        raise ValueError("optimizer must be 'adam' or 'adamw'")
    if not all(
        isinstance(getattr(args, name), bool)
        for name in ("use_mse", "use_l1", "use_ssim", "use_eagle")
    ):
        raise ValueError("use_mse, use_l1, use_ssim, and use_eagle must be true or false")
    for name in (
        "train_filter",
        "evaluate_only",
        "save_epoch_zero_diagnostics",
        "stream_filtering",
        "shuffle",
        "plot_window",
    ):
        if not isinstance(getattr(args, name), bool):
            raise ValueError(f"{name} must be true or false")
    if args.diagnostic_cases not in {"training_cases", "validation_cases"}:
        raise ValueError("diagnostic_cases must be 'training_cases' or 'validation_cases'")
    if require_image_loss and not any(
        (args.use_mse, args.use_l1, args.use_ssim, args.use_eagle)
    ):
        raise ValueError("At least one image loss must be enabled")
    if require_image_loss and not (
        (args.use_mse and args.lambda_mse > 0)
        or (args.use_l1 and args.lambda_l1 > 0)
        or (args.use_ssim and args.lambda_ssim > 0)
        or (args.use_eagle and args.lambda_eagle > 0)
    ):
        raise ValueError("At least one enabled image loss must have a positive weight")
    if args.n_freq_knots < 2 or not 0 <= args.max_gain_change <= 1:
        raise ValueError(
            "n_freq_knots must be at least two and max_gain_change must be between zero and one"
        )
    if (
        isinstance(args.preserve_low_frequency_knots, bool)
        or not 0 <= args.preserve_low_frequency_knots < args.n_freq_knots
    ):
        raise ValueError(
            "preserve_low_frequency_knots must be between zero and n_freq_knots - 1"
        )
    if not 0 <= args.adaptation_strength <= 1:
        raise ValueError("adaptation_strength must be between zero and one")
    if args.gradient_clip is not None and args.gradient_clip <= 0:
        raise ValueError("gradient_clip must be positive when provided")
    if args.resume_from and args.initialize_from:
        raise ValueError("Use either resume_from or initialize_from, not both")


def _ssim_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    data_range: float,
    evaluation_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable slice-wise SSIM loss for ``(z, y, x)`` CT volumes."""
    if data_range <= 0:
        raise ValueError("ssim_data_range must be positive")
    x, y = prediction[:, None], target[:, None]
    kernel = 11 if min(x.shape[-2:]) >= 11 else max(3, min(x.shape[-2:]) // 2 * 2 - 1)
    padding = kernel // 2
    mean_x = F.avg_pool2d(x, kernel, stride=1, padding=padding)
    mean_y = F.avg_pool2d(y, kernel, stride=1, padding=padding)
    var_x = F.avg_pool2d(x * x, kernel, 1, padding) - mean_x.square()
    var_y = F.avg_pool2d(y * y, kernel, 1, padding) - mean_y.square()
    covariance = F.avg_pool2d(x * y, kernel, 1, padding) - mean_x * mean_y
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    ssim = ((2 * mean_x * mean_y + c1) * (2 * covariance + c2)) / (
        (mean_x.square() + mean_y.square() + c1) * (var_x + var_y + c2)
    ).clamp_min(1e-12)
    loss_map = 1.0 - ssim
    if evaluation_mask is None:
        return loss_map.mean()
    mask = torch.as_tensor(
        evaluation_mask, device=loss_map.device, dtype=torch.bool
    )
    while mask.ndim < loss_map.ndim:
        mask = mask.unsqueeze(0)
    try:
        mask = mask.expand_as(loss_map)
    except RuntimeError as error:
        raise ValueError(
            f"SSIM evaluation mask shape {tuple(evaluation_mask.shape)} is "
            f"incompatible with loss-map shape {tuple(loss_map.shape)}"
        ) from error
    if not torch.any(mask):
        raise ValueError("SSIM evaluation mask contains no pixels")
    return loss_map.masked_select(mask).mean()


def _window_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "n_freq_knots": args.n_freq_knots,
        "max_gain_change": args.max_gain_change,
        "initial_filter_name": args.filter_name,
        "preserve_low_frequency_knots": getattr(
            args, "preserve_low_frequency_knots", 0
        ),
        "adaptation_strength": getattr(args, "adaptation_strength", 1.0),
    }


def dense_window_curvature(
    window: LearnableHilbertWindow, n_samples: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return differentiable mean-square curvature, maximum, and dense window.

    Curvature is evaluated after interpolation on the learned frequency window
    itself. It is not evaluated on raw knot parameters or on the Hilbert
    magnitude after applying the window.
    """
    _, dense_window = window.dense_positive_response(n_samples)
    loss_curvature, max_curvature = second_order_curvature(dense_window)
    return loss_curvature, max_curvature, dense_window


def _freeze_except_window(
    modules: list[torch.nn.Module], window: torch.nn.Module, train_filter: bool = True,
 ) -> None:
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    for parameter in window.parameters():
        parameter.requires_grad_(train_filter)
        parameter.grad = None
    window.train(train_filter)


def _export_window(
    window: LearnableHilbertWindow,
    output_dir: Path,
    epoch: int,
    save_plot: bool,
    plot_learned_knots: bool = False,
    dense_samples: int = 1025,
    lambda_curvature: float = 0.0,
    step: int | None = None,
) -> None:
    """Save the current DC-to-Nyquist learned response and optional comparison plot."""
    import csv

    window_dir = output_dir / "learned_hilbert_window"
    filter_csv_dir = output_dir / "filter_csv"
    window_dir.mkdir(parents=True, exist_ok=True)
    filter_csv_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        loss_curvature, max_abs_curvature, learned = dense_window_curvature(
            window, dense_samples
        )
        frequency_tensor = torch.linspace(
            0.0, 1.0, dense_samples, device=learned.device, dtype=learned.dtype
        )
        frequency = frequency_tensor.detach().cpu().numpy()
        learned_np = learned.detach().cpu().numpy()
        # The ideal Hilbert response has unit magnitude away from DC. The
        # learned window multiplies that response directly in CF4.
        hilbert_response = np.ones_like(learned_np)
        hilbert_response[0] = 0.0
        adapted_response = hilbert_response * learned_np
        knot_frequency = np.linspace(0.0, 1.0, window.n_freq_knots, dtype=np.float32)
        raw_knots = window.raw_freq_knots.detach().cpu().numpy()
        base_knot_gains = window._base_positive_response(window.n_freq_knots).detach().cpu().numpy()
        modulation_gains = window.modulation_knot_gains().detach().cpu().numpy()
        knot_gains = window.knot_gains().detach().cpu().numpy()
    artifact_tag = str(epoch) if step is None else f"step_{int(step):06d}"
    filter_columns = zip(frequency, learned_np, hilbert_response, adapted_response)
    np.savez(
        window_dir / f"learned_hilbert_window_{artifact_tag}.npz",
        frequency_normalized=frequency, window=learned_np,
        hilbert_response=hilbert_response, adapted_response=adapted_response,
    )
    latest_csv = window_dir / f"learned_hilbert_window_{artifact_tag}.csv"
    with latest_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frequency_normalized", "window", "hilbert_response", "adapted_response"))
        writer.writerows(filter_columns)
    epoch_csv = filter_csv_dir / (
        f"epoch_{epoch:03d}_filter.csv"
        if step is None
        else f"step_{int(step):06d}_filter.csv"
    )
    epoch_csv.write_bytes(latest_csv.read_bytes())
    (
        window_dir
        / f"learned_hilbert_window_{artifact_tag}_diagnostics.json"
    ).write_text(
        json.dumps(
            {
                "epoch": int(epoch),
                "global_step": None if step is None else int(step),
                "lambda_curvature": float(lambda_curvature),
                "loss_curvature": float(loss_curvature),
                "loss_weighted_curvature": float(lambda_curvature * loss_curvature),
                "max_abs_curvature": float(max_abs_curvature),
                "dense_frequency_response_samples": int(dense_samples),
                "dense_frequency_response_csv": latest_csv.name,
                "dense_frequency_response_npz": (
                    f"learned_hilbert_window_{artifact_tag}.npz"
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    np.savez(
        output_dir / "learned_hilbert_knots_latest.npz",
        normalized_frequency=knot_frequency,
        raw_knot=raw_knots,
        base_window_gain=base_knot_gains,
        modulation_gain=modulation_gains,
        window_gain=knot_gains,
    )
    with (output_dir / "learned_hilbert_knots_latest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "normalized_frequency", "raw_knot", "base_window_gain",
            "modulation_gain", "window_gain",
        ))
        writer.writerows(zip(
            knot_frequency, raw_knots, base_knot_gains, modulation_gains, knot_gains,
        ))
    if save_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        ax = axes[0]
        for name in DISPLAYED_FILTER_WINDOW:
            fixed = _build_frequency_window(name, 2048, dtype=torch.float32, device=torch.device("cpu"))
            ax.plot(frequency, fixed[:1025].numpy(), label=name)
        ax.plot(
            frequency, learned_np, linewidth=2,
            label=f"learned from {window.initial_filter_name}",
        )
        if plot_learned_knots:
            ax.scatter(knot_frequency, knot_gains, s=18, zorder=3, label="learned knots")
        ax.set(xlabel="Normalized absolute frequency (Nyquist = 1)", ylabel="Window gain", title="Hilbert frequency windows")
        ax.grid(True, alpha=0.3); ax.legend()
        axes[1].plot(frequency, hilbert_response, label="original Hilbert magnitude")
        axes[1].plot(frequency, adapted_response, label="adapted Hilbert magnitude")
        axes[1].set(xlabel="Normalized absolute frequency (Nyquist = 1)", ylabel="Relative magnitude", title="Effective filter response")
        axes[1].grid(True, alpha=0.3); axes[1].legend()
        fig.tight_layout(); fig.savefig(
            window_dir / f"learned_hilbert_window_{artifact_tag}.png", dpi=200
        ); plt.close(fig)


def _plot_loss_history(
    history: list[dict[str, Any]],
    output_dir: Path,
    *,
    use_mse: bool,
    use_l1: bool,
    use_ssim: bool,
    use_eagle: bool,
    use_reg_loss: bool = False,
    split: str = "training",
) -> None:
    """Plot losses for one split without mixing training and validation.

    Records use their global optimizer step when it is available so figures
    can be refreshed meaningfully between epoch boundaries. Legacy histories
    without ``global_step`` remain averaged by epoch.
    """
    history = [record for record in history if record.get("split", "training") == split]
    if not history:
        return
    if split == "training":
        from .epoch_loss_plot import save_epoch_loss_curve
        save_epoch_loss_curve(history, output_dir)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    use_global_step = all(
        record.get("global_step") is not None for record in history
    )
    group_key = "global_step" if use_global_step else "epoch"
    axis_label = "Global step" if use_global_step else "Epoch"
    grouped_values: dict[int, list[dict[str, Any]]] = {}
    for record in history:
        grouped_values.setdefault(int(record[group_key]), []).append(record)
    x_values = sorted(grouped_values)

    def means(key: str) -> list[float]:
        return [
            float(np.mean([float(record.get(key, 0.0)) for record in grouped_values[x]]))
            for x in x_values
        ]

    def roi_means(key: str) -> list[float]:
        return [summarize_roi_history(grouped_values[x])[key] for x in x_values]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(x_values, means("loss"), marker="o", label="total")
    axes[0].plot(x_values, means("loss_image"), marker="o", label="image")
    if use_mse:
        axes[0].plot(x_values, means("loss_mse"), label="MSE")
    if use_l1:
        axes[0].plot(x_values, means("loss_l1"), label="L1")
    if use_ssim:
        axes[0].plot(x_values, means("loss_ssim"), label="SSIM loss")
    if use_eagle:
        axes[0].plot(x_values, means("loss_eagle"), label="EAGLE")
    if use_reg_loss:
        for key in ("loss_reg", "loss_shape", "loss_energy"):
            axes[0].plot(x_values, roi_means(key), label=f"{key} (per ROI)")
    if any("loss_curvature" in record for record in history):
        axes[0].plot(x_values, means("loss_curvature"), label="curvature")
    axes[0].set(
        xlabel=axis_label,
        ylabel="Loss" if use_global_step else "Mean loss",
        title=f"{split.capitalize()} losses",
    )
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    if use_mse:
        axes[1].plot(
            x_values, means("loss_weighted_mse"), marker="o", label="weighted MSE"
        )
    if use_l1:
        axes[1].plot(x_values, means("loss_weighted_l1"), label="weighted L1")
    if use_ssim:
        axes[1].plot(
            x_values, means("loss_weighted_ssim"), marker="o", label="weighted SSIM"
        )
    if use_eagle:
        axes[1].plot(x_values, means("loss_weighted_eagle"), label="weighted EAGLE")
    axes[1].set(
        xlabel=axis_label,
        ylabel="Weighted loss" if use_global_step else "Mean weighted loss",
        title="Objective components",
    )
    if use_reg_loss:
        axes[1].plot(
            x_values,
            roi_means("loss_weighted_reg"),
            label="weighted Reg (per ROI)",
        )
    if any("loss_weighted_curvature" in record for record in history):
        axes[1].plot(
            x_values,
            means("loss_weighted_curvature"),
            label="weighted curvature",
        )
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{split}_loss_curves.png", dpi=200)
    plt.close(fig)


def _save_validation_history(history: list[dict[str, Any]], output_dir: Path, args: argparse.Namespace) -> None:
    """Save validation metrics and plot the slice-averaged image objective."""
    validation_history = [record for record in history if record.get("split") == "validation"]
    with (output_dir / "validation_history.json").open("w", encoding="utf-8") as stream:
        json.dump(validation_history, stream, indent=2)
    plot_history = []
    for record in validation_history:
        plotted = {**record, "loss_image": record["loss"]}
        for name in ("mse", "l1", "ssim", "eagle"):
            value = record.get(name, 0.0) if getattr(args, f"use_{name}") else 0.0
            plotted[f"loss_{name}"] = value
            plotted[f"loss_weighted_{name}"] = getattr(args, f"lambda_{name}") * value
        plot_history.append(plotted)
    _plot_loss_history(
        plot_history, output_dir, use_mse=args.use_mse, use_l1=args.use_l1,
        use_ssim=args.use_ssim, use_eagle=args.use_eagle, split="validation",
    )


def save_filter_case_diagnostics(
    case_dir: Path,
    epoch: int,
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    global_step: int | None = None,
) -> None:
    """Save filter-only reconstruction, target, and difference DICOM volumes."""
    artifact_tag = (
        f"epoch_{epoch:03d}"
        if global_step is None
        else f"step_{int(global_step):06d}"
    )
    diagnostic_dir = case_dir / artifact_tag
    _save_dicom_volume(
        prediction, diagnostic_dir / "adapted_filter", prefix="adapted_filter"
    )
    _save_dicom_volume(
        target, diagnostic_dir / "vendor_fd_target", prefix="vendor_fd"
    )
    _save_dicom_volume(
        prediction - target, diagnostic_dir / "difference", prefix="difference"
    )


def save_task_reconstruction(
    case_dir: Path,
    epoch: int,
    prediction: np.ndarray,
    slice_indices: list[int],
) -> None:
    """Save reference-free task slices and their global index mapping."""
    epoch_dir = case_dir / f"epoch_{epoch:03d}"
    _save_dicom_volume(
        prediction,
        epoch_dir / "task_reconstruction",
        prefix="task_reconstruction",
    )
    (epoch_dir / "global_slice_indices.json").write_text(
        json.dumps(slice_indices, indent=2), encoding="utf-8"
    )


def _cf3_cf5_wk_maps(geometry, device: torch.device, dtype: torch.dtype):
    """Rebinning maps on the CF1 midpoint grid (CF3) and the CF4 output grid (CF5).

    CF4's half-sample Hilbert kernel puts its output on ``col_coords``, half a
    column before the CF1 midpoints ``cf1_col_coords``.
    """
    return tuple(_build_wk_index_map(
        detector_mode=geometry.detector_mode, col_coords=col_coords,
        psi_list=geometry.psi_list, sdd=geometry.sdd, sod=geometry.sod,
        pitch_per_turn_orig=geometry.pitch_per_turn_orig,
        detector_psize_w=geometry.detector_psize_w,
        detector_rows=geometry.detector_rows, detector_cols=geometry.detector_cols,
        detector_rows_center=geometry.detector_rows_center, save_plot=False, dtype=dtype,
    ).to(device=device, dtype=dtype) for col_coords in (geometry.cf1_col_coords, geometry.col_coords))


def _filter_projections(
    sinogram: torch.Tensor,
    geometry,
    cf1: DifferentiableCF1Curve,
    cf345: CF345MergedModule,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fixed CF1-CF3, learned-kernel CF4, and fixed CF5-CF6."""
    wk_map, wk_map_cf5 = _cf3_cf5_wk_maps(geometry, device, dtype)
    td_mask = _build_td_mask(
        detector_mode=geometry.detector_mode, col_coords=geometry.col_coords,
        row_coords=geometry.row_coords, td_smoothing=geometry.td_smoothing,
        sdd=geometry.sdd, sod=geometry.sod,
        pitch_per_turn_orig=geometry.pitch_per_turn_orig,
        detector_psize_w=geometry.detector_psize_w, save_plot=False, dtype=dtype,
    ).to(device=device, dtype=dtype)
    total = int(geometry.total_projs)
    pieces = []
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        input_end = min(end + 1, total)
        filtered = cf345(
            cf1(
                sinogram[start:input_end], delta_s=geometry.delta_s,
                detector_psize_u=geometry.detector_psize_u,
                row_coords=geometry.cf1_row_coords, sdd=geometry.sdd,
                compute_device=device, cf1_output_on_cpu=False,
            ),
            detector_mode=geometry.detector_mode,
            detector_rows=geometry.detector_rows,
            wk_index_map_cf3=wk_map, col_coords_cf4=geometry.cf1_col_coords,
            wk_index_map_cf5=wk_map_cf5, col_coords_cf6=geometry.col_coords,
        )
        pieces.append(filtered[:end - start])
        print(f"Filtering projections: {end}/{total}", flush=True)
    return torch.cat(pieces, dim=0), td_mask


def _filter_projection_range(
    sinogram: torch.Tensor,
    geometry,
    cf1: DifferentiableCF1Curve,
    cf345: CF345MergedModule,
    start: int,
    end: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Filter only a global projection interval for streamed backprojection."""
    wk_map, wk_map_cf5 = _cf3_cf5_wk_maps(geometry, device, dtype)
    pieces = []
    for local_start in range(int(start), int(end), int(batch_size)):
        local_end = min(local_start + int(batch_size), int(end))
        input_end = min(local_end + 1, int(geometry.total_projs))
        filtered = cf345(
            cf1(
                sinogram[local_start:input_end], delta_s=geometry.delta_s,
                detector_psize_u=geometry.detector_psize_u,
                row_coords=geometry.cf1_row_coords, sdd=geometry.sdd,
                compute_device=device, cf1_output_on_cpu=False,
            ),
            detector_mode=geometry.detector_mode,
            detector_rows=geometry.detector_rows,
            wk_index_map_cf3=wk_map, col_coords_cf4=geometry.cf1_col_coords,
            wk_index_map_cf5=wk_map_cf5, col_coords_cf6=geometry.col_coords,
        )
        pieces.append(filtered[:local_end - local_start])
    return torch.cat(pieces, dim=0)


def _prepare_stream_filtering(
    sinogram: torch.Tensor,
    geometry,
    cf1: DifferentiableCF1Curve,
    cf345: CF345MergedModule,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
):
    """Build the mask and lazy projection provider used by streamed filtering."""
    td_mask = _build_td_mask(
        detector_mode=geometry.detector_mode,
        col_coords=geometry.col_coords,
        row_coords=geometry.row_coords,
        td_smoothing=geometry.td_smoothing,
        sdd=geometry.sdd,
        sod=geometry.sod,
        pitch_per_turn_orig=geometry.pitch_per_turn_orig,
        detector_psize_w=geometry.detector_psize_w,
        save_plot=False,
        dtype=dtype,
    ).to(device=device, dtype=dtype)
    filtered = torch.empty(0, device=device, dtype=dtype)

    def filtered_provider(start: int, end: int) -> torch.Tensor:
        return _filter_projection_range(
            sinogram,
            geometry,
            cf1,
            cf345,
            start,
            end,
            batch_size,
            device,
            dtype,
        )

    return filtered, td_mask, filtered_provider


def _backproject_z_chunk(
    filtered: torch.Tensor,
    geometry,
    backprojector: KatsevichBackprojectionGPU,
    td_mask: torch.Tensor,
    z_start: int,
    z_end: int,
    device: torch.device,
    dtype: torch.dtype,
    hu_calibration: bool,
    filtered_provider=None,
    manual_calibration: bool = False,
    calibration_a: float | None = None,
    calibration_b: float | None = None,
) -> torch.Tensor:
    """Backproject only one z chunk and keep its local autograd graph."""
    x = torch.as_tensor(geometry.x_coord, device=device, dtype=dtype)
    y = torch.as_tensor(geometry.y_coord, device=device, dtype=dtype)
    z = torch.as_tensor(geometry.z_coord, device=device, dtype=dtype)
    nx, ny = int(x.numel()), int(y.numel())
    x_grid, y_grid = torch.meshgrid(x, y, indexing="xy")
    reconstructed = backprojector(
        g_filtered=filtered, g_filtered_provider=filtered_provider,
        gantry_begin_z=geometry.gantry_begin_z,
        gantry_movements=geometry.gantry_movements, total_projs=geometry.total_projs,
        source_pos=geometry.source_pos, lambda_0=geometry.lambda_0,
        delta_s=geometry.delta_s, pitch_per_turn_orig=geometry.pitch_per_turn_orig,
        sod=geometry.sod, sdd=geometry.sdd, detector_mode=geometry.detector_mode,
        detector_psize_u=geometry.detector_psize_u,
        detector_psize_w=geometry.detector_psize_w,
        detector_cols=geometry.detector_cols, detector_rows=geometry.detector_rows,
        col_coords=geometry.col_coords, row_coords=geometry.cf1_row_coords,
        x=x, y=y, z_chunk=z[z_start:z_end],
        x_vox=x_grid.view(1, 1, nx, ny), y_vox=y_grid.view(1, 1, nx, ny),
        Nx=nx, Ny=ny,
        dx=float(x[1] - x[0]) if nx >= 2 else 1.0,
        dy=float(y[1] - y[0]) if ny >= 2 else 1.0,
        td_mask=td_mask, device=device,
    ).contiguous()
    reconstructed = apply_hu_calibration(
        reconstructed,
        geometry,
        hu_calibration=hu_calibration,
        manual_calibration=manual_calibration,
        calibration_a=calibration_a,
        calibration_b=calibration_b,
    )
    if getattr(geometry, "flip_x_direction", False):
        reconstructed = torch.flip(reconstructed, dims=[2])
    return reconstructed


def apply_hu_calibration(
    reconstructed: torch.Tensor,
    geometry: Any,
    *,
    hu_calibration: bool,
    manual_calibration: bool = False,
    calibration_a: float | None = None,
    calibration_b: float | None = None,
) -> torch.Tensor:
    """Apply either geometry-based or per-case linear HU calibration."""
    if hu_calibration and manual_calibration:
        raise ValueError(
            "hu_calibration and manual_calibration are mutually exclusive"
        )
    if hu_calibration:
        hu_factor = float(geometry.hu_factor)
        if not math.isfinite(hu_factor) or hu_factor == 0.0:
            raise ValueError("geometry.hu_factor must be finite and nonzero")
        return 1000.0 * (reconstructed - hu_factor) / hu_factor
    if manual_calibration:
        if calibration_a is None or calibration_b is None:
            raise ValueError("Manual HU calibration requires case values a and b")
        a, b = float(calibration_a), float(calibration_b)
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("Manual HU calibration values a and b must be finite")
        return a * reconstructed + b
    return reconstructed


def validate_hu_calibration_cases(
    *,
    hu_calibration: Any,
    manual_calibration: Any,
    cases: list[dict[str, Any]],
    require_calibration: bool,
    context: str,
) -> None:
    """Validate calibration mode and per-case manual linear factors."""
    if not isinstance(hu_calibration, bool):
        raise ValueError("hu_calibration must be true or false")
    if not isinstance(manual_calibration, bool):
        raise ValueError("manual_calibration must be true or false")
    if hu_calibration and manual_calibration:
        raise ValueError(
            "hu_calibration and manual_calibration are mutually exclusive; "
            "set hu_calibration=false when using manual a and b"
        )
    if manual_calibration:
        for index, case in enumerate(cases, 1):
            missing = [name for name in ("a", "b") if case.get(name) is None]
            if missing:
                raise ValueError(
                    f"{context} case {index} ({case.get('patient_id', '?')}) is "
                    f"missing manual calibration value(s): {', '.join(missing)}"
                )
            for name in ("a", "b"):
                value = case[name]
                try:
                    numeric_value = float(value)
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"{context} case {index} manual calibration {name} "
                        "must be a finite number"
                    ) from error
                if isinstance(value, bool) or not math.isfinite(numeric_value):
                    raise ValueError(
                        f"{context} case {index} manual calibration {name} "
                        "must be a finite number"
                    )
                case[name] = numeric_value
        return
    if not hu_calibration:
        message = (
            f"NO HU CALIBRATION: {context} has hu_calibration=false and "
            "manual_calibration=false; reconstructed values will remain in "
            "the native Katsevich scale"
        )
        logger.warning(message)
        if require_calibration:
            raise ValueError(message + "; training has been stopped")


def _apply_geometry_overrides(geometry: Any, config: Any, detector_mode: str | None) -> None:
    """Apply optional YAML geometry overrides after DICOM geometry loading."""
    if config:
        if isinstance(config, (str, Path)):
            with Path(config).open("r", encoding="utf-8") as stream:
                config = yaml.safe_load(stream) or {}
        if not isinstance(config, dict):
            raise TypeError("geometry_config must be a mapping or a YAML path")
        for key, value in config.items():
            name = str(key).replace("-", "_")
            if not hasattr(geometry, name):
                raise ValueError(f"Unknown geometry override: {name}")
            setattr(geometry, name, value)
    if detector_mode is not None:
        geometry.detector_mode = str(detector_mode)


def _build_roi_regularizer(args: argparse.Namespace):
    """Combine shared loss settings with each training case's ROI definitions."""
    if args.use_reg_loss is False:
        return build_roi_spectral_loss(False, None)
    options = args.reg_loss
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("loss.reg_loss must be a mapping when enabled")
    if "roi_by_case" in options:
        raise ValueError("Move loss.reg_loss.roi_by_case entries to cases[].rois")
    case_ids = [str(case["patient_id"]).strip() for case in args.cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("ROI regularization requires unique training patient_id values")
    roi_by_case = {
        case_id: case["rois"]
        for case_id, case in zip(case_ids, args.cases) if "rois" in case
    }
    return build_roi_spectral_loss(args.use_reg_loss, {**options, "roi_by_case": roi_by_case})


def _prepare_roi_regularizer(args: argparse.Namespace):
    """Validate ROI bounds from image headers before loading projections/training.

    The reader transposes its intermediate image array back to DICOM Rows,
    Columns in load_scan_from_paths, so these are final output coordinates.
    """
    regularizer = _build_roi_regularizer(args)
    if regularizer is None:
        return None
    from pydicom import dcmread
    from KatNet.dataset.read_proj import _naturally_sorted_file_names

    case_ids = [str(case["patient_id"]).strip() for case in args.cases]
    regularizer.validate_case_ids(case_ids)
    shapes = {}
    for case_id, case in zip(case_ids, args.cases):
        if case_id not in regularizer.roi_by_case:
            continue
        folder = str(case["target_img"])
        files = _naturally_sorted_file_names(folder, dicom_only=True)
        if not files:
            files = _naturally_sorted_file_names(folder, dicom_only=False)
        if not files:
            raise ValueError(f"No target images for ROI case {case_id}: {folder}")
        dimensions = set()
        for name in files:
            header = dcmread(Path(folder) / name, stop_before_pixels=True)
            if int(getattr(header, "NumberOfFrames", 1)) != 1:
                raise ValueError("ROI training expects single-frame DICOM slices")
            dimensions.add((int(header.Rows), int(header.Columns)))
        if len(dimensions) != 1:
            raise ValueError(f"Inconsistent target image dimensions for ROI case {case_id}")
        shapes[case_id] = (len(files), *dimensions.pop())
    count = regularizer.validate_dataset(shapes)
    logger.info("Validated %d training ROI-slice pairs on final output coordinates", count)
    return regularizer
