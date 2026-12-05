r"""Plot losses from a training- or validation-history JSON file.
python -m KatNet.train.plot_training_loss_trends `
  "outputs\katnet\experiment2_katnet_learnable\cf1_filter_0928\training_history.json" `
  --interval 1488

python -m KatNet.train.plot_training_loss_trends `
  "outputs\katnet\experiment2_katnet_learnable\cf1_filter_0928\validation_history.json" `
  --split validation
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


LOSS_KEY_CANDIDATES = {
    "weighted_mse": ("loss_weighted_mse", "loss_weighted_l2"),
    "weighted_ssim": ("loss_weighted_ssim",),
    "weighted_curvature": ("loss_weighted_curvature",),
    "filter_gradient_norm": ("filter_gradient_norm",),
    "cf1_gradient_norm": ("cf1_gradient_norm",),
}


def load_history(path: str | Path) -> list[dict[str, Any]]:
    """Load a history list, also accepting a checkpoint containing ``history``."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("history")
    if not isinstance(payload, list) or not all(
        isinstance(record, dict) for record in payload
    ):
        raise ValueError(
            f"{path} must contain a JSON record list or an object with a "
            "'history' record list"
        )
    return payload


def _resolve_loss_keys(
    records: list[dict[str, Any]],
) -> dict[str, str]:
    available = {key for record in records for key in record}
    resolved = {}
    for output_name, candidates in LOSS_KEY_CANDIDATES.items():
        source_key = next((key for key in candidates if key in available), None)
        if source_key is None:
            raise ValueError(
                f"Training history is missing {output_name}; expected one of: "
                + ", ".join(candidates)
            )
        resolved[output_name] = source_key
    return resolved


def interval_mean_losses(
    history: list[dict[str, Any]], interval: int = 100
) -> tuple[list[dict[str, float | int]], dict[str, str]]:
    """Average weighted training losses in global-step bins."""
    if isinstance(interval, bool) or not isinstance(interval, int) or interval <= 0:
        raise ValueError("interval must be a positive integer")
    training = [
        record
        for record in history
        if record.get("split", "training") == "training"
        and record.get("global_step") is not None
    ]
    if not training:
        raise ValueError("Training history contains no training records with global_step")
    loss_keys = _resolve_loss_keys(training)
    buckets: dict[int, list[dict[str, float | int]]] = defaultdict(list)
    for record_index, record in enumerate(training):
        raw_step = record["global_step"]
        if isinstance(raw_step, bool):
            raise ValueError(f"Record {record_index} has an invalid global_step")
        step = int(raw_step)
        if step < 1 or float(raw_step) != step:
            raise ValueError(
                f"Record {record_index} global_step must be a positive integer"
            )
        values: dict[str, float | int] = {"global_step": step}
        for output_name, source_key in loss_keys.items():
            try:
                value = float(record[source_key])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Record at global step {step} has no numeric {source_key}"
                ) from error
            if not math.isfinite(value):
                raise ValueError(
                    f"Record at global step {step} has non-finite {source_key}"
                )
            values[output_name] = value
        buckets[(step - 1) // interval].append(values)

    rows: list[dict[str, float | int]] = []
    for bucket_index in sorted(buckets):
        records = buckets[bucket_index]
        steps = [int(record["global_step"]) for record in records]
        rows.append(
            {
                "step_interval_start": bucket_index * interval + 1,
                "step_interval_end": (bucket_index + 1) * interval,
                "observed_step_start": min(steps),
                "observed_step_end": max(steps),
                "mean_global_step": math.fsum(steps) / len(steps),
                "record_count": len(records),
                **{
                    name: math.fsum(float(record[name]) for record in records)
                    / len(records)
                    for name in loss_keys
                },
            }
        )
    return rows, loss_keys


def save_interval_means(
    rows: list[dict[str, float | int]], output_path: Path
) -> None:
    """Write the plotted interval means for inspection or further analysis."""
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validation_loss_points(
    history: list[dict[str, Any]],
) -> list[tuple[int, float]]:
    """Return finite ``(global_step, loss)`` points for validation records."""
    points: list[tuple[int, float]] = []
    for record_index, record in enumerate(history):
        if record.get("split") != "validation":
            continue
        raw_step = record.get("global_step")
        if isinstance(raw_step, bool) or raw_step is None:
            raise ValueError(
                f"Validation record {record_index} has an invalid global_step"
            )
        step = int(raw_step)
        if step < 1 or float(raw_step) != step:
            raise ValueError(
                f"Validation record {record_index} global_step must be a "
                "positive integer"
            )
        try:
            loss = float(record["loss"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Validation record at global step {step} has no numeric loss"
            ) from error
        if not math.isfinite(loss):
            raise ValueError(
                f"Validation record at global step {step} has non-finite loss"
            )
        points.append((step, loss))
    if not points:
        raise ValueError("History contains no validation records with loss values")
    return sorted(points)


def plot_validation_loss(
    points: list[tuple[int, float]],
    output_dir: str | Path,
    *,
    dpi: int = 200,
) -> Path:
    """Save the recorded validation loss as one title-free curve."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = output_dir / "validation_loss.png"
    steps, losses = zip(*points)
    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.plot(
        steps,
        losses,
        color="tab:blue",
        marker="o",
        markersize=3,
        label="Validation loss",
    )
    axis.set(xlabel="Step", ylabel="Loss")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_interval_means(
    rows: list[dict[str, float | int]],
    output_dir: str | Path,
    *,
    interval: int,
    dpi: int = 200,
) -> tuple[Path, Path, Path, Path, Path]:
    """Save separate and combined loss plots, gradients, and interval means."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [float(row["mean_global_step"]) for row in rows]
    mse = [float(row["weighted_mse"]) for row in rows]
    ssim = [float(row["weighted_ssim"]) for row in rows]
    curvature = [float(row["weighted_curvature"]) for row in rows]

    cf1_grad_norm = [float(row["cf1_gradient_norm"]) for row in rows]
    filter_grad_norm = [float(row["filter_gradient_norm"]) for row in rows]

    image_path = output_dir / f"weighted_mse_ssim_loss_interval_{interval}.png"
    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.plot(steps, mse, marker="o", markersize=3, label="Weighted MSE")
    axis.plot(steps, ssim, marker="o", markersize=3, label="Weighted SSIM loss")
    axis.set(
        xlabel="Step",
        ylabel="Loss",
    )
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(image_path, dpi=dpi)
    plt.close(fig)

    curvature_path = (
        output_dir / f"weighted_curvature_loss_interval_{interval}.png"
    )
    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.plot(
        steps,
        curvature,
        color="tab:green",
        marker="o",
        markersize=3,
        label="Weighted curvature loss",
    )
    axis.set(
        xlabel="Step",
        ylabel="Loss",
    )
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(curvature_path, dpi=dpi)
    plt.close(fig)

    total_loss = [
        mse_value + ssim_value + curvature_value
        for mse_value, ssim_value, curvature_value in zip(mse, ssim, curvature)
    ]
    training_loss_path = output_dir / f"training_loss_interval_{interval}.png"
    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.plot(
        steps,
        total_loss,
        color="tab:blue",
        marker="o",
        markersize=3,
        label="Training loss",
    )
    axis.set(
        xlabel="Step",
        ylabel="Loss",
    )
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(training_loss_path, dpi=dpi)
    plt.close(fig)

    csv_path = output_dir / f"weighted_loss_interval_means_{interval}.csv"
    save_interval_means(rows, csv_path)

    gradient_path = output_dir / f"gradient_norms_interval_{interval}.png"
    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.plot(
        steps,
        cf1_grad_norm,
        color="tab:orange",
        marker="o",
        markersize=3,
        label="CF1 gradient norm",
    )
    axis.plot(
        steps,
        filter_grad_norm,
        color="tab:purple",
        marker="o",
        markersize=3,
        label="Filter gradient norm",
    )
    axis.set(
        xlabel="Step",
        ylabel="Gradient norm",
    )
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(gradient_path, dpi=dpi)     
    plt.close(fig)

    return image_path, curvature_path, training_loss_path, csv_path, gradient_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", help="Path to a training or validation history")
    parser.add_argument(
        "--interval",
        type=int,
        default=100,
        help=(
            "Number of global steps per training mean-loss interval "
            "(default: 100)"
        ),
    )
    parser.add_argument(
        "--split",
        choices=("auto", "training", "validation"),
        default="auto",
        help="History split to plot (default: infer from records)",
    )
    parser.add_argument(
        "--output-dir",
        help="Output directory (default: directory containing the history)",
    )
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")

    history_path = Path(args.history)
    history = load_history(history_path)
    output_dir = (
        Path(args.output_dir) if args.output_dir else history_path.resolve().parent
    )
    selected_split = args.split
    if selected_split == "auto":
        observed_splits = {
            str(record.get("split", "training")) for record in history
        }
        selected_split = (
            "validation"
            if observed_splits == {"validation"}
            else "training"
        )

    if selected_split == "validation":
        points = validation_loss_points(history)
        output_path = plot_validation_loss(points, output_dir, dpi=args.dpi)
        print(f"Saved {len(points)} validation loss points:")
        print(output_path)
        return

    rows, source_keys = interval_mean_losses(history, args.interval)
    outputs = plot_interval_means(
        rows, output_dir, interval=args.interval, dpi=args.dpi
    )
    print(
        "Loss fields: "
        + ", ".join(f"{name}={key}" for name, key in source_keys.items())
    )
    for name in source_keys:
        if all(float(row[name]) == 0.0 for row in rows):
            print(f"Warning: {source_keys[name]} is zero in every interval")
    print(f"Saved {len(rows)} interval means:")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
