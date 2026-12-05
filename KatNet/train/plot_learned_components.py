"""Create publication-ready CF1-kernel and learned-filter figures.

Run with::

    python -m KatNet.train.plot_learned_components --config path/to/config.yaml

The script reads a training checkpoint and writes a learned-filter figure,
plus a CF1-kernel figure when the checkpoint contains CF1 parameters.
Neither figure has a title; captions can therefore be supplied by LaTeX.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from KatNet.layers.frequency_windows import _build_frequency_window

from KatNet.train.learnable_hilbert_window import LearnableHilbertWindow


_TOP_LEVEL_KEYS = {"checkpoint", "output_directory", "cf1_kernel", "filter"}
_KERNEL_DEFAULTS: dict[str, Any] = {
    "output_file": "cf1_kernel.pdf",
    "decimal_places": 4,
    "annotation_font_size": 10.0,
    "axis_font_size": 12.0,
    "tick_font_size": 10.0,
    "colorbar_font_size": 10.0,
    "figure_size": [6.5, 5.5],
    "dpi": 300,
    "colormap": "coolwarm",
    "color_limit": None,
    "show_colorbar": True,
    "transparent": False,
}
_FILTER_DEFAULTS: dict[str, Any] = {
    "output_file": "learned_filter.pdf",
    "samples": 1025,
    "font_size": 12.0,
    "legend_font_size": 11.0,
    "line_width": 2.2,
    "figure_size": [6.5, 4.5],
    "dpi": 300,
    "show_grid": True,
    "transparent": False,
    "original_label": "Original",
    "learned_label": "Learned",
    "original_color": "#555555",
    "learned_color": "#0072B2",
    "comparison_windows": [],
}


def _as_mapping(value: object, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a YAML mapping")
    return {str(key).strip().replace("-", "_"): item for key, item in value.items()}


def _positive_number(value: object, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _positive_integer(value: object, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    result = int(value)
    if result != value or result < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return result


def _figure_size(value: object, name: str) -> tuple[float, float]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 2
    ):
        raise ValueError(f"{name} must contain [width, height]")
    return (
        _positive_number(value[0], f"{name}[0]"),
        _positive_number(value[1], f"{name}[1]"),
    )


def _resolve_path(value: object, base_directory: Path) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = base_directory / path
    return path.resolve()


def _validate_output_name(value: object, name: str) -> str:
    output_name = str(value).strip()
    if not output_name:
        raise ValueError(f"{name} must not be empty")
    if Path(output_name).suffix.lower() not in {".pdf", ".png", ".svg"}:
        raise ValueError(f"{name} must use a .pdf, .png, or .svg extension")
    return output_name


def load_plot_config(config_path: str | Path) -> dict[str, Any]:
    """Load, normalize, and validate a learned-component plot configuration."""
    import yaml

    config_path = Path(config_path).resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        raw_config = yaml.safe_load(stream)
    config = _as_mapping(raw_config, "configuration")
    unknown_top_level = set(config) - _TOP_LEVEL_KEYS
    if unknown_top_level:
        raise ValueError(
            "Unknown top-level setting(s): " + ", ".join(sorted(unknown_top_level))
        )
    missing = {"checkpoint", "output_directory"} - set(config)
    if missing:
        raise ValueError("Missing setting(s): " + ", ".join(sorted(missing)))

    base_directory = config_path.parent
    checkpoint = _resolve_path(config["checkpoint"], base_directory)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    output_directory = _resolve_path(config["output_directory"], base_directory)

    kernel_input = _as_mapping(config.get("cf1_kernel"), "cf1_kernel")
    unknown_kernel = set(kernel_input) - set(_KERNEL_DEFAULTS)
    if unknown_kernel:
        raise ValueError(
            "Unknown cf1_kernel setting(s): " + ", ".join(sorted(unknown_kernel))
        )
    kernel = {**_KERNEL_DEFAULTS, **kernel_input}
    kernel["output_file"] = _validate_output_name(
        kernel["output_file"], "cf1_kernel.output_file"
    )
    kernel["decimal_places"] = _positive_integer(
        kernel["decimal_places"], "cf1_kernel.decimal_places", minimum=0
    )
    if kernel["decimal_places"] > 12:
        raise ValueError("cf1_kernel.decimal_places must not exceed 12")
    for key in (
        "annotation_font_size",
        "axis_font_size",
        "tick_font_size",
        "colorbar_font_size",
    ):
        kernel[key] = _positive_number(kernel[key], f"cf1_kernel.{key}")
    kernel["figure_size"] = _figure_size(
        kernel["figure_size"], "cf1_kernel.figure_size"
    )
    kernel["dpi"] = _positive_integer(kernel["dpi"], "cf1_kernel.dpi")
    if kernel["color_limit"] is not None:
        kernel["color_limit"] = _positive_number(
            kernel["color_limit"], "cf1_kernel.color_limit"
        )
    for key in ("show_colorbar", "transparent"):
        if not isinstance(kernel[key], bool):
            raise ValueError(f"cf1_kernel.{key} must be true or false")

    filter_input = _as_mapping(config.get("filter"), "filter")
    unknown_filter = set(filter_input) - set(_FILTER_DEFAULTS)
    if unknown_filter:
        raise ValueError(
            "Unknown filter setting(s): " + ", ".join(sorted(unknown_filter))
        )
    filter_settings = {**_FILTER_DEFAULTS, **filter_input}
    filter_settings["output_file"] = _validate_output_name(
        filter_settings["output_file"], "filter.output_file"
    )
    filter_settings["samples"] = _positive_integer(
        filter_settings["samples"], "filter.samples", minimum=3
    )
    for key in ("font_size", "legend_font_size", "line_width"):
        filter_settings[key] = _positive_number(filter_settings[key], f"filter.{key}")
    filter_settings["figure_size"] = _figure_size(
        filter_settings["figure_size"], "filter.figure_size"
    )
    filter_settings["dpi"] = _positive_integer(filter_settings["dpi"], "filter.dpi")
    for key in ("show_grid", "transparent"):
        if not isinstance(filter_settings[key], bool):
            raise ValueError(f"filter.{key} must be true or false")
    comparison_windows = filter_settings["comparison_windows"]
    if not isinstance(comparison_windows, list) or any(
        not isinstance(name, str) or not name.strip()
        for name in comparison_windows
    ):
        raise ValueError("filter.comparison_windows must be a list of filter names")
    filter_settings["comparison_windows"] = [
        name.strip() for name in comparison_windows
    ]

    return {
        "checkpoint": checkpoint,
        "output_directory": output_directory,
        "cf1_kernel": kernel,
        "filter": filter_settings,
    }


def _load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # Compatibility with older PyTorch versions.
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint must contain a mapping")
    return dict(checkpoint)


def _checkpoint_kernel(checkpoint: Mapping[str, Any]) -> np.ndarray:
    state = checkpoint.get("cf1_state_dict")
    if not isinstance(state, Mapping) or "residual_kernel" not in state:
        raise ValueError("Checkpoint does not contain a learned CF1 residual kernel")
    tensor = torch.as_tensor(state["residual_kernel"]).detach().cpu()
    if tensor.ndim != 5 or tuple(tensor.shape[:2]) != (1, 1):
        raise ValueError(
            "CF1 residual kernel must have shape (1, 1, lambda, w, alpha), "
            f"got {tuple(tensor.shape)}"
        )
    return tensor[0, 0].numpy().astype(np.float64, copy=False)


def _checkpoint_filter_curves(
    checkpoint: Mapping[str, Any], samples: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    state = checkpoint.get("window_state_dict")
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint does not contain a learned filter window")
    window_config = dict(checkpoint.get("window_config", {}))
    original = LearnableHilbertWindow(**window_config).eval()
    learned = LearnableHilbertWindow(**window_config).eval()
    learned.load_state_dict(state, strict=True)
    with torch.no_grad():
        frequency, original_curve = original.dense_positive_response(samples)
        _, learned_curve = learned.dense_positive_response(samples)
    return (
        frequency.cpu().numpy(),
        original_curve.cpu().numpy(),
        learned_curve.cpu().numpy(),
    )


def _fixed_filter_curves(
    names: Sequence[str], samples: int
) -> dict[str, np.ndarray]:
    """Build fixed CF4 windows on the learned curve's frequency grid."""
    length = 2 * (samples - 1)
    return {
        name: _build_frequency_window(
            name, length, dtype=torch.float32, device=torch.device("cpu")
        )[:samples].numpy()
        for name in names
    }


def _format_kernel_value(value: float, decimal_places: int) -> str:
    rounding_threshold = 0.5 * 10.0 ** (-decimal_places)
    if abs(value) < rounding_threshold:
        value = 0.0
    return f"{value:.{decimal_places}f}"


def _plot_cf1_kernel(
    kernel: np.ndarray, settings: Mapping[str, Any], output_path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lambda_size, w_size, alpha_size = kernel.shape
    lambda_offsets = np.arange(lambda_size) - lambda_size // 2
    w_offsets = np.arange(w_size) - w_size // 2
    alpha_offsets = np.arange(alpha_size) - alpha_size // 2
    panel_count = int(w_size)
    column_count = min(3, panel_count)
    row_count = int(math.ceil(panel_count / column_count))
    base_width, base_height = settings["figure_size"]
    figure, axes = plt.subplots(
        row_count,
        column_count,
        squeeze=False,
        figsize=(base_width * column_count, base_height * row_count),
        constrained_layout=True,
    )

    configured_limit = settings["color_limit"]
    color_limit = (
        float(configured_limit)
        if configured_limit is not None
        else max(float(np.max(np.abs(kernel))), 1.0e-12)
    )
    active_axes = []
    image = None
    for w_index, w_offset in enumerate(w_offsets):
        axis = axes.flat[w_index]
        active_axes.append(axis)
        matrix = kernel[:, w_index, :]
        image = axis.imshow(
            matrix,
            cmap=str(settings["colormap"]),
            vmin=-color_limit,
            vmax=color_limit,
            interpolation="nearest",
            aspect="equal",
        )
        axis.set_xticks(range(alpha_size), labels=alpha_offsets)
        axis.set_yticks(range(lambda_size), labels=lambda_offsets)
        axis.set_xlabel(
            r"Detector-column offset $\Delta\alpha$",
            fontsize=settings["axis_font_size"],
        )
        axis.set_ylabel(
            r"Projection-angle offset $\Delta\lambda$",
            fontsize=settings["axis_font_size"],
        )
        axis.tick_params(labelsize=settings["tick_font_size"])
        if panel_count > 1:
            axis.set_title(
                rf"$\Delta w={w_offset:+d}$", fontsize=settings["axis_font_size"],
            )
        for row_index in range(lambda_size):
            for column_index in range(alpha_size):
                value = float(matrix[row_index, column_index])
                axis.text(
                    column_index,
                    row_index,
                    _format_kernel_value(value, settings["decimal_places"]),
                    horizontalalignment="center",
                    verticalalignment="center",
                    color="white" if abs(value) > 0.55 * color_limit else "black",
                    fontsize=settings["annotation_font_size"],
                )

    for axis in axes.flat[panel_count:]:
        axis.set_visible(False)
    if settings["show_colorbar"] and image is not None:
        colorbar = figure.colorbar(image, ax=active_axes, shrink=0.86)
        colorbar.set_label(
            "CF1 residual coefficient", fontsize=settings["colorbar_font_size"],
        )
        colorbar.ax.tick_params(labelsize=settings["tick_font_size"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=settings["dpi"],
        bbox_inches="tight",
        transparent=settings["transparent"],
    )
    plt.close(figure)


def _plot_filter_curves(
    frequency: np.ndarray,
    original: np.ndarray,
    learned: np.ndarray,
    comparisons: Mapping[str, np.ndarray],
    settings: Mapping[str, Any],
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=settings["figure_size"])
    for name, curve in comparisons.items():
        axis.plot(
            frequency, curve, linewidth=settings["line_width"], label=name
        )
    axis.plot(
        frequency,
        original,
        color=settings["original_color"],
        linewidth=settings["line_width"],
        linestyle="--",
        label=str(settings["original_label"]),
    )
    axis.plot(
        frequency,
        learned,
        color=settings["learned_color"],
        linewidth=settings["line_width"],
        label=str(settings["learned_label"]),
    )
    axis.set_xlabel(
        "Normalized absolute frequency (Nyquist = 1)", fontsize=settings["font_size"],
    )
    axis.set_ylabel("Window gain", fontsize=settings["font_size"])
    axis.set_xlim(float(frequency[0]), float(frequency[-1]))
    axis.tick_params(labelsize=settings["font_size"])
    if settings["show_grid"]:
        axis.grid(True, alpha=0.3)
    axis.legend(fontsize=settings["legend_font_size"], frameon=False)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=settings["dpi"],
        bbox_inches="tight",
        transparent=settings["transparent"],
    )
    plt.close(figure)


def run_plot_config(config_path: str | Path) -> tuple[Path | None, Path]:
    """Generate available component figures and return their paths."""
    config = load_plot_config(config_path)
    checkpoint = _load_checkpoint(config["checkpoint"])
    output_directory = config["output_directory"]
    kernel_settings = config["cf1_kernel"]
    filter_settings = config["filter"]

    has_cf1 = checkpoint.get("cf1_state_dict") is not None
    kernel_path = (
        _resolve_path(kernel_settings["output_file"], output_directory)
        if has_cf1 else None
    )
    filter_path = _resolve_path(filter_settings["output_file"], output_directory)
    if kernel_path == filter_path:
        raise ValueError("CF1 kernel and filter output files must be different")

    kernel = _checkpoint_kernel(checkpoint) if has_cf1 else None
    frequency, original, learned = _checkpoint_filter_curves(
        checkpoint, filter_settings["samples"]
    )
    comparisons = _fixed_filter_curves(
        filter_settings["comparison_windows"], filter_settings["samples"]
    )
    if kernel is not None and kernel_path is not None:
        _plot_cf1_kernel(kernel, kernel_settings, kernel_path)
    _plot_filter_curves(
        frequency, original, learned, comparisons, filter_settings, filter_path
    )
    return kernel_path, filter_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot learned CF1 and Hilbert-filter parameters"
    )
    parser.add_argument("--config", required=True, help="Path to the YAML config")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    kernel_path, filter_path = run_plot_config(args.config)
    if kernel_path is None:
        print("No learned CF1 kernel in checkpoint; skipped CF1 figure.")
    else:
        print(f"Saved CF1 kernel figure: {kernel_path}")
    print(f"Saved learned filter figure: {filter_path}")


if __name__ == "__main__":
    main()
