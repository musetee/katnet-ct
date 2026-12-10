"""Train Katsevich CF1 and/or the learnable frequency-domain filter.

Supports the legacy reference-based image objective and reference-free phantom
task objectives without an image-domain network. Learnable CF1 is available
for supervised reference-based training.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

try:
    from Eagle_Loss.eagle_loss import Eagle_Loss
except ImportError:  # optional: only needed when loss.use_eagle is true
    class Eagle_Loss:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "loss.use_eagle requires the Eagle_Loss package "
                "(https://github.com/sypsyp97/Eagle_Loss) on PYTHONPATH"
            )
from KatNet.layers.cf1 import DifferentiableCF1Curve
from KatNet.layers.cf345 import CF345MergedModule
from KatNet.layers.backprojection import KatsevichBackprojectionGPU
from KatNet.layers.frequency_windows import _build_frequency_window
from KatNet.layers.weighting import _build_td_mask
from KatNet.io import load_reconstruction_scan, save_tiff

from .cf1_learnable import LearnableCF1Derivative
from .plateau_scheduler import scheduler_patience
from .slice_selection import slice_bounds, training_slice_start
from .plateau_scheduler import attach_scheduler, step_scheduler, optimizer_signature_matches, save_learning_rate_history
from .validation_schedule import normalize_schedule, validation_due, end_epoch_validation_due, validation_state
from .inference_resources import InferenceResources
from .filter_adapter_common import (
    FILTER_TRAINING_DEFAULTS,
    _apply_geometry_overrides,
    _backproject_z_chunk,
    _export_window,
    _filter_projection_range,
    _filter_projections,
    _freeze_except_window,
    _plot_loss_history,
    _prepare_stream_filtering,
    _prepare_roi_regularizer,
    _save_validation_history,
    _ssim_loss,
    _window_config,
    dense_window_curvature,
    early_stopping_state,
    filter_change_below_thresholds,
    filter_convergence_streak,
    filter_response_change,
    normalize_training_cases,
    save_filter_convergence_history,
    save_filter_case_diagnostics,
    save_task_reconstruction,
    update_early_stopping,
    validate_hu_calibration_cases,
    validate_filter_training_args,
)
from .learnable_hilbert_window import LearnableHilbertWindow
from .losses.roi_spectral_loss import summarize_roi_history
from .losses.task_based_filter_loss import TaskBasedFilterLoss

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
logger = logging.getLogger(__name__)
LOG_LEVEL_NAMES = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
MIB = 1024 ** 2
SupervisedDataCache = dict[
    tuple[str, str, bool, int], tuple[np.ndarray, np.ndarray, Any]
]

cf1_kernel_decimal_places = 1

def _configure_training_logging(args: argparse.Namespace) -> Path | None:
    """Configure console and optional output-relative training-file logging."""
    console_level = getattr(logging, str(args.log_level).upper())
    file_level = getattr(logging, str(args.file_log_level).upper())
    handlers: list[logging.Handler] = []
    console = logging.StreamHandler()
    console.setLevel(console_level)
    console.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    )
    handlers.append(console)

    log_path = None
    if args.log_file is not None:
        log_path = Path(args.log_file).expanduser()
        if not log_path.is_absolute():
            log_path = Path(args.output_dir).expanduser() / log_path
        log_path = log_path.resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(
            log_path, mode="a", encoding="utf-8"
        )
        file_handler.setLevel(file_level)
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
            )
        )
        handlers.append(file_handler)

    logging.basicConfig(
        level=min(handler.level for handler in handlers),
        handlers=handlers,
        force=True,
    )
    if log_path is not None:
        logger.info("Writing training log to %s", log_path)
    return log_path


def _log_learnable_component_status(args: argparse.Namespace) -> None:
    """Report the resolved CF1/CF4 switches for training or evaluation."""
    mode = "EVALUATION" if args.evaluate_only else "TRAINING"
    absolute_cf1 = bool(getattr(args, "cf1_absolute_residual", False))
    logger.info("Learnable reconstruction component status:")
    logger.info("  Run mode: %s", mode)
    logger.info(
        "  Learnable CF1 derivative kernel (learnable CF1): %s "
        "[learnable_cf1.enabled=%s]",
        "ON" if args.train_cf1 else "OFF",
        str(bool(args.train_cf1)).lower(),
    )
    logger.info(
        "  Learnable CF1 residual parameterization: %s "
        "[learnable_cf1.absolute_residual=%s]",
        (
            LearnableCF1Derivative.ABSOLUTE_PARAMETERIZATION
            if absolute_cf1
            else LearnableCF1Derivative.PARAMETERIZATION
        ),
        str(absolute_cf1).lower(),
    )
    logger.info(
        "  Learnable CF4 Hilbert-filter window (learnable CF4): %s "
        "[adaptive_filter.enabled=%s]",
        "ON" if args.train_filter else "OFF",
        str(bool(args.train_filter)).lower(),
    )
    if args.evaluate_only:
        logger.info(
            "  Evaluation mode: enabled learnable components are used with "
            "parameters frozen."
        )
        if not args.train_filter:
            logger.info(
                "  Learnable CF4 is disabled: checkpoint CF4 weights are "
                "ignored and the fixed '%s' CF4 window is used.",
                args.filter_name,
            )


def _use_learnable_cf4(args: argparse.Namespace) -> bool:
    """Disable the learnable CF4 path when evaluation explicitly turns it off."""
    return not args.evaluate_only or bool(args.train_filter)


def _save_training_history(
    history: list[dict[str, Any]], output_dir: Path
) -> None:
    """Keep the machine-readable JSON history and tabular CSV log in sync."""
    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    preferred_fields = [
        "epoch",
        "global_step",
        "split",
        "case_name",
        "z_start",
        "z_end",
        "loss",
        "loss_total",
        "loss_image",
        "loss_base",
    ]
    available_fields = {key for record in history for key in record}
    fieldnames = [
        key for key in preferred_fields if key in available_fields
    ] + sorted(available_fields - set(preferred_fields))
    with (output_dir / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        if not fieldnames:
            return
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def _cuda_memory_stats(device: torch.device) -> dict[str, float] | None:
    """Return current and peak PyTorch CUDA allocator usage in MiB."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return {
        "allocated_mib": torch.cuda.memory_allocated(device) / MIB,
        "reserved_mib": torch.cuda.memory_reserved(device) / MIB,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / MIB,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB,
    }


def _log_backward_cuda_memory(
    *,
    device: torch.device,
    case_name: str,
    z_start: int,
    z_end: int,
    before: dict[str, float] | None,
) -> dict[str, float]:
    """Log CUDA allocator usage measured specifically around backward()."""
    after = _cuda_memory_stats(device)
    if before is None or after is None:
        return {}
    logger.info(
        "Backward GPU memory | case=%s z=[%d:%d] | "
        "before allocated=%.1f MiB reserved=%.1f MiB | "
        "after allocated=%.1f MiB reserved=%.1f MiB | "
        "backward peak allocated=%.1f MiB reserved=%.1f MiB",
        case_name,
        z_start,
        z_end,
        before["allocated_mib"],
        before["reserved_mib"],
        after["allocated_mib"],
        after["reserved_mib"],
        after["peak_allocated_mib"],
        after["peak_reserved_mib"],
    )
    return {
        "backward_memory_before_allocated_mib": before["allocated_mib"],
        "backward_memory_before_reserved_mib": before["reserved_mib"],
        "backward_memory_after_allocated_mib": after["allocated_mib"],
        "backward_memory_after_reserved_mib": after["reserved_mib"],
        "backward_memory_peak_allocated_mib": after["peak_allocated_mib"],
        "backward_memory_peak_reserved_mib": after["peak_reserved_mib"],
    }


def _save_step_volume_tiff(
    volume_tensor: torch.Tensor,
    output_dir: Path,
    *,
    volume_name: str,
    case_name: str,
    global_step: int,
    z_start: int,
    z_end: int,
) -> Path:
    """Save one named interval z-chunk volume as a float32 TIFF stack."""
    if volume_name not in {"reconstruction", "target"}:
        raise ValueError(f"Unsupported step TIFF volume name: {volume_name}")
    case_tag = "".join(
        character if character.isalnum() or character in "-_." else "_"
        for character in str(case_name).strip()
    ) or "case"
    destination = output_dir / "step_reconstructions" / case_tag
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / (
        f"{volume_name}_step_{int(global_step):06d}_"
        f"z_{int(z_start):04d}_{int(z_end):04d}.tiff"
    )
    volume = (
        volume_tensor.detach().to(device="cpu", dtype=torch.float32).numpy()
    )
    save_tiff(path, volume)
    logger.info(
        "Saved step %d %s for case=%s z=[%d:%d] to %s",
        global_step,
        volume_name,
        case_name,
        z_start,
        z_end,
        path,
    )
    return path


def _save_step_reconstruction_tiff(
    prediction: torch.Tensor,
    output_dir: Path,
    **metadata: Any,
) -> Path:
    """Save one interval reconstruction z chunk."""
    return _save_step_volume_tiff(
        prediction,
        output_dir,
        volume_name="reconstruction",
        **metadata,
    )


def _save_step_target_tiff(
    target: torch.Tensor,
    output_dir: Path,
    **metadata: Any,
) -> Path:
    """Save the target paired with one interval reconstruction z chunk."""
    return _save_step_volume_tiff(
        target,
        output_dir,
        volume_name="target",
        **metadata,
    )


def _load_manifest_training_cases(
    dataset_config: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build supervised training/validation cases from paired manifest rows."""
    if not isinstance(dataset_config, dict):
        raise TypeError("YAML 'dataset' must be a mapping")
    allowed = {
        "manifest",
        "data_root",
        "doses",
        "slice_thicknesses",
        "kernel",
        "kernels",
        "patient_ids",
        "validation_patient_ids",
    }
    unknown = set(dataset_config) - allowed
    if unknown:
        raise ValueError(
            "Unknown dataset option(s): " + ", ".join(sorted(unknown))
        )
    manifest = dataset_config.get("manifest")
    if not isinstance(manifest, (str, Path)) or not str(manifest).strip():
        raise ValueError("dataset.manifest must be a non-empty path")
    raw_doses = dataset_config.get("doses", ["fd"])
    if isinstance(raw_doses, str):
        raw_doses = [raw_doses]
    if not isinstance(raw_doses, list) or not raw_doses:
        raise ValueError("dataset.doses must be a non-empty string list")
    doses = {
        str(value).strip().casefold()
        for value in raw_doses
        if str(value).strip()
    }
    if not doses or len(doses) != len(raw_doses):
        raise ValueError("dataset.doses cannot contain empty or duplicate values")

    raw_thicknesses = dataset_config.get("slice_thicknesses")
    slice_thicknesses: set[str] | None = None
    if raw_thicknesses is not None:
        if isinstance(raw_thicknesses, str):
            raw_thicknesses = [raw_thicknesses]
        if not isinstance(raw_thicknesses, list) or not raw_thicknesses:
            raise ValueError(
                "dataset.slice_thicknesses must be null, a string, or a "
                "non-empty string list"
            )
        normalized_thicknesses = [
            str(value).strip().casefold().replace(" ", "")
            for value in raw_thicknesses
        ]
        if (
            not all(normalized_thicknesses)
            or len(set(normalized_thicknesses)) != len(normalized_thicknesses)
        ):
            raise ValueError(
                "dataset.slice_thicknesses cannot contain empty or duplicate values"
            )
        slice_thicknesses = set(normalized_thicknesses)

    if "kernel" in dataset_config and "kernels" in dataset_config:
        raise ValueError(
            "Configure either dataset.kernel or dataset.kernels, not both"
        )
    raw_kernels = dataset_config.get(
        "kernels", dataset_config.get("kernel")
    )
    kernels: set[str] | None = None
    if raw_kernels is not None:
        if isinstance(raw_kernels, str):
            raw_kernels = [raw_kernels]
        if not isinstance(raw_kernels, list) or not raw_kernels:
            raise ValueError(
                "dataset.kernel(s) must be null, a string, or a non-empty "
                "string list"
            )
        normalized_kernels = [
            str(value).strip().casefold() for value in raw_kernels
        ]
        if (
            not all(normalized_kernels)
            or len(set(normalized_kernels)) != len(normalized_kernels)
        ):
            raise ValueError(
                "dataset.kernel(s) cannot contain empty or duplicate values"
            )
        kernels = set(normalized_kernels)

    def normalize_patient_ids(name: str) -> set[str] | None:
        raw_ids = dataset_config.get(name)
        if raw_ids is None:
            return None
        if not isinstance(raw_ids, list) or not raw_ids:
            raise ValueError(
                f"dataset.{name} must be a non-empty list or null"
            )
        normalized = {
            str(value).strip().casefold()
            for value in raw_ids
            if str(value).strip()
        }
        if not normalized or len(normalized) != len(raw_ids):
            raise ValueError(
                f"dataset.{name} cannot contain empty or duplicate values"
            )
        return normalized

    patient_ids = normalize_patient_ids("patient_ids")
    validation_patient_ids = (
        normalize_patient_ids("validation_patient_ids") or set()
    )
    if patient_ids is not None:
        overlap = patient_ids & validation_patient_ids
        if overlap:
            raise ValueError(
                "dataset.patient_ids and validation_patient_ids overlap: "
                + ", ".join(sorted(overlap))
            )

    from KatNet.dataset.manifest import ScanManifestDataset

    manifest_path = Path(manifest).expanduser()
    data_root_value = dataset_config.get("data_root")
    data_root = (
        Path(data_root_value).expanduser()
        if data_root_value is not None
        else None
    )
    dataset = ScanManifestDataset(manifest_path, data_root=data_root)
    cases: list[dict[str, Any]] = []
    validation_cases: list[dict[str, Any]] = []
    selected_rows = 0
    skipped_missing_projection = 0
    skipped_missing_image = 0
    skipped_rows: list[str] = []
    available_patients: set[str] = set()
    for index in range(len(dataset)):
        row = dataset[index]
        patient = str(row.get("patient_id", "")).strip()
        patient_key = patient.casefold()
        dose = str(row.get("dose", "")).strip().casefold()
        slice_thickness = str(
            row.get("slice_thickness", "") or ""
        ).strip().casefold().replace(" ", "")
        kernel = str(row.get("kernel", "") or "").strip().casefold()
        if patient:
            available_patients.add(patient_key)
        if dose not in doses:
            continue
        if (
            slice_thicknesses is not None
            and slice_thickness not in slice_thicknesses
        ):
            continue
        if kernels is not None and kernel not in kernels:
            continue
        is_validation = patient_key in validation_patient_ids
        if not is_validation and (
            patient_ids is not None and patient_key not in patient_ids
        ):
            continue
        selected_rows += 1
        projection_path = str(row.get("proj_folder", "")).strip()
        image_path = str(row.get("img_folder", "")).strip()
        if not projection_path:
            skipped_missing_projection += 1
            skipped_rows.append(
                f"row {index + 1} ({patient or 'unknown patient'} "
                f"{dose or 'unknown dose'} "
                f"{slice_thickness or 'unknown thickness'} "
                f"{kernel or 'unknown kernel'}): proj_path is empty"
            )
            continue
        if not image_path:
            skipped_missing_image += 1
            skipped_rows.append(
                f"row {index + 1} ({patient or 'unknown patient'} "
                f"{dose or 'unknown dose'} "
                f"{slice_thickness or 'unknown thickness'} "
                f"{kernel or 'unknown kernel'}): img_path is empty"
            )
            continue
        case: dict[str, Any] = {
            "patient_id": patient,
            "dose": dose,
            "proj": projection_path,
            "target_img": image_path,
        }
        for name in ("slice_thickness", "kernel", "a", "b"):
            value = row.get(name)
            if value is not None and str(value).strip():
                case[name] = value
        (validation_cases if is_validation else cases).append(case)

    requested_patients = (patient_ids or set()) | validation_patient_ids
    if requested_patients:
        missing_patients = sorted(requested_patients - available_patients)
        if missing_patients:
            raise ValueError(
                "Configured dataset patient IDs are absent from the manifest: "
                + ", ".join(missing_patients)
            )
    if not cases:
        raise ValueError(
            "No paired manifest rows match the dataset dose, slice-thickness, "
            "kernel, and patient selections; "
            "training requires non-empty proj_path and img_path"
        )
    if validation_patient_ids:
        paired_validation_ids = {
            str(case["patient_id"]).strip().casefold()
            for case in validation_cases
        }
        missing_validation = sorted(
            validation_patient_ids - paired_validation_ids
        )
        if missing_validation:
            raise ValueError(
                "No paired manifest row for validation patient(s) at the "
                "selected dose(s): " + ", ".join(missing_validation)
            )
    metadata = {
        "dataset_manifest": str(manifest_path),
        "dataset_data_root": None if data_root is None else str(data_root),
        "dataset_doses": sorted(doses),
        "dataset_slice_thicknesses": (
            None if slice_thicknesses is None else sorted(slice_thicknesses)
        ),
        "dataset_kernels": None if kernels is None else sorted(kernels),
        "dataset_patient_ids": (
            None if patient_ids is None else sorted(patient_ids)
        ),
        "dataset_validation_patient_ids": sorted(
            {
                str(case["patient_id"]).strip()
                for case in validation_cases
            }
        ),
        "dataset_validation_case_count": len(validation_cases),
        "dataset_selected_rows": selected_rows,
        "dataset_skipped_missing_projection": skipped_missing_projection,
        "dataset_skipped_missing_image": skipped_missing_image,
        "dataset_skipped_rows": skipped_rows,
    }
    return cases, validation_cases, metadata


def load_scan_from_paths(**kwargs):
    """Load a scan lazily so configuration tools do not require DICOM packages."""
    from KatNet.dataset.mayo_2020_dataset import load_scan_from_paths as load_scan

    return load_scan(**kwargs)


def _load_supervised_case_data(
    args: argparse.Namespace,
    case: dict[str, Any],
    cache: SupervisedDataCache | None = None,
) -> tuple[np.ndarray, np.ndarray, Any]:
    """Load one paired scan, optionally reusing CPU data cached in RAM."""
    cache_key = (
        str(case["proj"]),
        str(case["target_img"]),
        bool(args.reverse_projection_order),
        int(args.projection_downsample_factor),
    )
    if cache is not None and cache_key in cache:
        projection, target_images, geometry = cache[cache_key]
        logger.debug(
            "Reusing RAM-cached supervised data for patient=%s",
            str(case["patient_id"]).strip(),
        )
        return projection, target_images, copy.deepcopy(geometry)

    projection, target_images, geometry = load_scan_from_paths(
        proj_folder=cache_key[0],
        img_folder=cache_key[1],
        if_reverse_projection_order=cache_key[2],
        projection_downsample_factor=cache_key[3],
    )
    _apply_geometry_overrides(
        geometry, args.geometry_config, args.detector_mode
    )
    projection = np.ascontiguousarray(projection, dtype=np.float32)
    target_images = np.ascontiguousarray(target_images, dtype=np.float32)
    if cache is not None:
        cache[cache_key] = (
            projection,
            target_images,
            copy.deepcopy(geometry),
        )
        logger.info(
            "Cached supervised data in RAM: patient=%s, projection=%.1f MiB, "
            "target=%.1f MiB",
            str(case["patient_id"]).strip(),
            projection.nbytes / MIB,
            target_images.nbytes / MIB,
        )
    return projection, target_images, geometry


def _case_calibration_kwargs(
    args: argparse.Namespace, case: dict[str, Any]
) -> dict[str, Any]:
    """Return the per-case manual calibration passed to backprojection."""
    return {
        "manual_calibration": args.manual_calibration,
        "calibration_a": case.get("a"),
        "calibration_b": case.get("b"),
    }


def _initialize_filter_convergence(
    args: argparse.Namespace,
    window: LearnableHilbertWindow,
    output_dir: Path,
) -> tuple[list[dict[str, Any]], int, torch.Tensor | None]:
    """Restore convergence history and capture the current dense response."""
    if not args.filter_convergence_enabled:
        return [], 0, None
    history_path = output_dir / "filter_convergence_history.json"
    records = (
        json.loads(history_path.read_text(encoding="utf-8"))
        if args.resume_from and history_path.is_file()
        else []
    )
    streak = filter_convergence_streak(records, args) if records else 0
    with torch.no_grad():
        _, response = window.dense_positive_response(args.filter_loss_samples)
    return records, streak, response.detach().clone()


def _update_filter_convergence(
    args: argparse.Namespace,
    window: LearnableHilbertWindow,
    output_dir: Path,
    epoch: int,
    records: list[dict[str, Any]],
    streak: int,
    previous_response: torch.Tensor | None,
) -> tuple[bool, int, torch.Tensor | None]:
    """Record one epoch's filter update and report whether it converged."""
    if not args.filter_convergence_enabled:
        return False, streak, previous_response
    if previous_response is None:
        raise RuntimeError("Missing the previous dense filter response")
    with torch.no_grad():
        _, current_response = window.dense_positive_response(
            args.filter_loss_samples
        )
        current_response = current_response.detach().clone()
    change = filter_response_change(previous_response, current_response)
    candidate = {"epoch": epoch, **change}
    below_thresholds = filter_change_below_thresholds(candidate, args)
    streak = streak + 1 if below_thresholds else 0
    converged = streak >= args.filter_convergence_patience
    record = {
        **candidate,
        "relative_l2_threshold": args.filter_convergence_relative_l2_threshold,
        "max_abs_threshold": args.filter_convergence_max_abs_threshold,
        "below_thresholds": below_thresholds,
        "consecutive_converged_checks": streak,
        "required_consecutive_checks": args.filter_convergence_patience,
        "converged": converged,
    }
    records.append(record)
    save_filter_convergence_history(records, output_dir, args)
    logger.info("Filter convergence epoch %d: %s", epoch, record)
    return converged, streak, current_response


def _load_window(
    args: argparse.Namespace, device: torch.device
) -> tuple[LearnableHilbertWindow, dict[str, Any] | None]:
    path = args.resume_from or args.initialize_from
    checkpoint = None
    restore_learnable_cf4 = _use_learnable_cf4(args)
    if path:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if restore_learnable_cf4:
            if "window_state_dict" not in checkpoint:
                raise ValueError(
                    "Checkpoint does not contain a learnable Hilbert window"
                )
            config = checkpoint.get("window_config", {})
            saved_args = checkpoint.get("args", {})
            args.n_freq_knots = int(
                config.get(
                    "n_freq_knots",
                    checkpoint["window_state_dict"]["raw_freq_knots"].numel(),
                )
            )
            args.max_gain_change = float(
                config.get(
                    "max_gain_change",
                    saved_args.get("max_gain_change", args.max_gain_change),
                )
            )
            args.filter_name = str(
                config.get(
                    "initial_filter_name",
                    saved_args.get("filter_name", args.filter_name),
                )
            )
            args.preserve_low_frequency_knots = int(
                config.get(
                    "preserve_low_frequency_knots",
                    saved_args.get(
                        "preserve_low_frequency_knots",
                        args.preserve_low_frequency_knots,
                    ),
                )
            )
            args.adaptation_strength = float(
                config.get(
                    "adaptation_strength",
                    saved_args.get(
                        "adaptation_strength", args.adaptation_strength
                    ),
                )
            )
            logger.info("Loading learnable CF4 weights from %s", path)
        else:
            logger.info(
                "Ignoring learnable CF4 weights in %s because evaluation has "
                "adaptive_filter.enabled=false",
                path,
            )
    window = LearnableHilbertWindow(**_window_config(args)).to(device)
    if checkpoint is not None and restore_learnable_cf4:
        window.load_state_dict(checkpoint["window_state_dict"])
    return window, checkpoint


def _cf1_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "kernel_size_lambda": int(args.cf1_kernel_size_lambda),
        "kernel_size_w": int(args.cf1_kernel_size_w),
        "kernel_size_alpha": int(args.cf1_kernel_size_alpha),
        "residual_init_std": float(args.cf1_residual_init_std),
    }


def _load_cf1(
    args: argparse.Namespace,
    device: torch.device,
    checkpoint: dict[str, Any] | None,
) -> torch.nn.Module:
    """Build fixed CF1 or restore the YAML-selected learnable CF1 module."""
    if not args.train_cf1:
        return DifferentiableCF1Curve().to(device)
    parameterization = (
        LearnableCF1Derivative.ABSOLUTE_PARAMETERIZATION
        if args.cf1_absolute_residual
        else LearnableCF1Derivative.PARAMETERIZATION
    )
    if checkpoint is not None and "cf1_state_dict" in checkpoint:
        state = checkpoint["cf1_state_dict"]
        saved_parameterization = checkpoint.get("cf1_parameterization")
        if saved_parameterization is None:
            extra_state = state.get("_extra_state")
            if isinstance(extra_state, dict):
                saved_parameterization = extra_state.get("parameterization")
        checkpoint_parameterization = (
            saved_parameterization
            or LearnableCF1Derivative.ABSOLUTE_PARAMETERIZATION
        )
        supported_parameterizations = {
            LearnableCF1Derivative.PARAMETERIZATION,
            LearnableCF1Derivative.ABSOLUTE_PARAMETERIZATION,
        }
        if checkpoint_parameterization not in supported_parameterizations:
            raise ValueError(
                "Unsupported CF1 checkpoint parameterization: "
                f"{checkpoint_parameterization}"
            )
        if checkpoint_parameterization != parameterization:
            requested_value = (
                "true"
                if checkpoint_parameterization
                == LearnableCF1Derivative.ABSOLUTE_PARAMETERIZATION
                else "false"
            )
            raise ValueError(
                "CF1 checkpoint parameterization does not match the YAML. "
                "Set learnable_cf1.absolute_residual: "
                f"{requested_value} for this checkpoint, or use a matching "
                "checkpoint."
            )
        if parameterization == LearnableCF1Derivative.ABSOLUTE_PARAMETERIZATION:
            logger.info(
                "Loading CF1 checkpoint in absolute-residual mode K=K0+R. "
                "The stored residual is applied without geometry scaling."
            )
        saved_config = dict(checkpoint.get("cf1_config", {}))
        # Checkpoints written before detector-row expansion implicitly used
        # unit support along w.
        if saved_config:
            saved_config.setdefault("kernel_size_w", 1)
        expected_config = _cf1_config(args)
        if saved_config and saved_config != expected_config:
            raise ValueError(
                "Checkpoint learnable CF1 configuration differs from YAML; "
                "use matching kernel sizes or start without that checkpoint"
            )
        cf1 = LearnableCF1Derivative(
            **_cf1_config(args),
            residual_parameterization=parameterization,
        ).to(device)
        cf1.load_state_dict(state.copy())
    elif args.resume_from:
        raise ValueError(
            "Cannot resume learnable CF1 training from a checkpoint without "
            "cf1_state_dict; use initialize_from to start a new CF1 kernel"
        )
    else:
        cf1 = LearnableCF1Derivative(
            **_cf1_config(args),
            residual_parameterization=parameterization,
        ).to(device)
    return cf1


def _optimizer_signature(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    return {
        "type": type(optimizer).__name__.lower(),
        "groups": [
            {
                "name": group["name"],
                "param_names": list(group["param_names"]),
                "lr": group["lr"],
                "weight_decay": group["weight_decay"],
            }
            for group in optimizer.param_groups
        ],
    }


def _build_optimizer(
    window: LearnableHilbertWindow,
    args: argparse.Namespace,
    cf1: torch.nn.Module | None = None,
) -> torch.optim.Optimizer:
    groups = []
    if args.train_filter:
        parameters = [
            parameter
            for parameter in window.parameters()
            if parameter.requires_grad
        ]
        if not parameters:
            raise ValueError("The adaptive filter has no trainable parameters")
        groups.append(
            {
                "name": "filter",
                "params": parameters,
                "param_names": [
                    name
                    for name, parameter in window.named_parameters()
                    if parameter.requires_grad
                ],
                "lr": args.lr,
                "weight_decay": args.weight_decay,
            }
        )
    if args.train_cf1:
        if cf1 is None:
            raise ValueError("train_cf1=true requires a learnable CF1 module")
        cf1_parameters = [
            parameter for parameter in cf1.parameters() if parameter.requires_grad
        ]
        if not cf1_parameters:
            raise ValueError("The learnable CF1 module has no trainable parameters")
        groups.append(
            {
                "name": "cf1",
                "params": cf1_parameters,
                "param_names": [
                    name
                    for name, parameter in cf1.named_parameters()
                    if parameter.requires_grad
                ],
                "lr": args.lr if args.cf1_lr is None else args.cf1_lr,
                "weight_decay": args.cf1_weight_decay,
            }
        )
    if not groups:
        raise ValueError(
            "Training requires the adaptive filter and/or learnable CF1 to be "
            "enabled"
        )
    optimizer_class = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[
        args.optimizer
    ]
    return optimizer_class(groups)


def _restore_optimizer(
    checkpoint: dict[str, Any] | None,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
) -> tuple[int, list[dict[str, Any]]]:
    if checkpoint is None or not args.resume_from:
        args.checkpoint_restore_mode = (
            "initialize" if checkpoint is not None else "new"
        )
        args.resume_case_index = 0
        args.resume_z_start = 0
        args.global_step = 0
        attach_scheduler(optimizer, args)
        return 0, []
    state = checkpoint.get("optimizer_state_dict")
    saved_signature = checkpoint.get("optimizer_signature")
    current_signature = _optimizer_signature(optimizer)
    if state is None or not optimizer_signature_matches(saved_signature, current_signature):
        raise ValueError(
            "Checkpoint optimizer settings differ; use initialize_from to start "
            "a new filter-only experiment"
        )
    saved_args = checkpoint.get("args", {})
    exact_keys = (
        "cases",
        "validation_cases",
        "use_mse",
        "use_l1",
        "use_ssim",
        "use_eagle",
        "lambda_mse",
        "lambda_l1",
        "lambda_ssim",
        "lambda_eagle",
        "use_reg_loss",
        "lambda_reg",
        "reg_loss",
        "loss_hu_min",
        "loss_hu_max",
        "ssim_data_range",
        "use_circular_fov_loss",
        "circular_fov_diameter",
        "projection_downsample_factor",
        "z_chunk_size",
        "hu_calibration",
        "manual_calibration",
        "reverse_projection_order",
        "early_stop",
        "early_stop_unit",
        "validation_unit",
        "validation_interval",
        "early_stop_patience",
        "early_stop_min_delta",
        "early_stop_min_steps",
        "validation_step_interval",
        "filter_convergence_enabled",
        "filter_convergence_relative_l2_threshold",
        "filter_convergence_max_abs_threshold",
        "filter_convergence_patience",
        "filter_convergence_min_epochs",
        "geometry_config",
        "detector_mode",
        "seed",
        "shuffle",
        "task_filter_training_enabled",
        "task_mode",
        "task_primary_weight",
        "task_constraint_weight",
        "task_hu_anchor_weight",
        "task_hu_anchor_scale",
        "task_eps",
        "task_data",
        "task_roi",
        "task_targets",
        "train_filter",
        "train_cf1",
        "cf1_absolute_residual",
        "cf1_kernel_size_lambda",
        "cf1_kernel_size_w",
        "cf1_kernel_size_alpha",
        "cf1_lr",
        "cf1_weight_decay",
        "lambda_cf1_regularization",
        "cf1_dc_weight",
        "cf1_residual_weight",
    )
    changed = [
        key
        for key in exact_keys
        if key in saved_args and saved_args[key] != getattr(args, key, None)
    ]
    if changed:
        raise ValueError(
            f"Exact resume configuration differs for {changed}; use "
            "initialize_from for a new experiment"
        )
    optimizer.load_state_dict(state)
    for group, metadata in zip(optimizer.param_groups, current_signature["groups"]):
        group.update({key: value for key, value in metadata.items() if key != "lr"})
    args.checkpoint_restore_mode = "resume"
    history = list(checkpoint.get("history", []))
    args.resume_case_index = int(checkpoint.get("resume_case_index", 0))
    args.resume_z_start = int(checkpoint.get("resume_z_start", 0))
    if all(key in checkpoint for key in ("resume_epoch", "resume_case_index", "resume_z_start")):
        logger.info("Resume data cursor: epoch index=%d, patient index=%d, next z-start=%d. RNG state and partial-epoch aggregates are not restored; this is not bitwise-exact continuation.", checkpoint["resume_epoch"], args.resume_case_index, args.resume_z_start)
    else:
        logger.warning("Checkpoint has no complete patient/chunk cursor: restarting at the beginning of saved epoch index %d; not an exact mid-epoch continuation.", checkpoint.get("epoch", 0))
        args.resume_case_index = 0
        args.resume_z_start = 0
    args.global_step = int(
        checkpoint.get(
            "global_step",
            sum(
                1
                for record in history
                if record.get("split", "training") == "training"
                and "case_name" in record
            ),
        )
    )
    attach_scheduler(optimizer, args, checkpoint)
    return int(
        checkpoint.get("resume_epoch", checkpoint.get("epoch", 0))
    ), history


def _training_checkpoint(
    args: argparse.Namespace,
    window: LearnableHilbertWindow,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    history: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
    cf1: torch.nn.Module | None = None,
) -> dict[str, Any]:
    checkpoint = {
        "epoch": epoch,
        "training_objective": (
            f"reference_free_{args.task_mode}_filter"
            if getattr(args, "task_filter_training_enabled", False)
            else (
                "katsevich_cf1_and_filter_to_vendor_fd"
                if args.train_cf1 and args.train_filter
                else (
                    "katsevich_cf1_to_vendor_fd"
                    if args.train_cf1
                    else "katsevich_filter_to_vendor_fd"
                )
            )
        ),
        "window_config": _window_config(args),
        "window_state_dict": window.state_dict(),
        "history": history,
        "args": vars(args).copy(),
    }
    if optimizer is not None:
        checkpoint.update(
            optimizer_state_dict=optimizer.state_dict(),
            optimizer_signature=_optimizer_signature(optimizer),
        )
        scheduler = getattr(optimizer, "_validation_scheduler", None)
        if scheduler is not None:
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    if isinstance(cf1, LearnableCF1Derivative):
        checkpoint.update(
            cf1_config=_cf1_config(args),
            cf1_parameterization=cf1.parameterization,
            cf1_state_dict=cf1.state_dict(),
        )
    if extra:
        checkpoint.update(extra)
    return checkpoint


def _step_validation_due(args: argparse.Namespace, global_step: int) -> bool:
    """Return whether this completed z-chunk step triggers validation."""
    return (
        validation_due(args, unit="step", value=global_step)
    )


def _best_validation_step(
    history: list[dict[str, Any]], min_delta: float
) -> int | None:
    """Rebuild the best validation step using the configured improvement rule."""
    best_loss = math.inf
    stale_checks = 0
    best_step = None
    for record in history:
        if record.get("split") != "validation" or "loss" not in record:
            continue
        best_loss, stale_checks, improved = update_early_stopping(
            record["loss"], best_loss, stale_checks, min_delta
        )
        if improved and record.get("global_step") is not None:
            best_step = int(record["global_step"])
    return best_step


def _step_early_stopping_state(
    history: list[dict[str, Any]], args: argparse.Namespace
) -> tuple[float, int, int | None, int | None]:
    """Rebuild step-mode stopping state, including warm-up semantics."""
    best_loss = math.inf
    stale_checks = 0
    best_epoch = None
    best_step = None
    for record in history:
        if (
            record.get("split") != "validation"
            or record.get("early_stop_unit") != "step"
            or "loss" not in record
            or record.get("global_step") is None
        ):
            continue
        best_loss, stale_checks, improved = update_early_stopping(
            record["loss"], best_loss, stale_checks, args.early_stop_min_delta
        )
        step = int(record["global_step"])
        if step < args.early_stop_min_steps:
            stale_checks = 0
        if improved:
            best_epoch = int(record["epoch"])
            best_step = step
    return best_loss, stale_checks, best_epoch, best_step


def _configure_trainable_reconstruction_modules(
    modules: list[torch.nn.Module],
    window: LearnableHilbertWindow,
    cf1: torch.nn.Module,
    args: argparse.Namespace,
) -> None:
    """Freeze fixed stages and enable only the YAML-selected trainable parts."""
    training_enabled = not args.evaluate_only
    _freeze_except_window(
        modules,
        window,
        train_filter=training_enabled and args.train_filter,
    )
    for parameter in cf1.parameters():
        parameter.requires_grad_(training_enabled and args.train_cf1)
        parameter.grad = None
    cf1.train(training_enabled and args.train_cf1)


def _export_scaled_cf1(cf1, destination, tag, geometry=None):
    """Record the stored residual and geometry-specific effective kernel."""
    destination.mkdir(parents=True, exist_ok=True)
    residual = cf1.residual_kernel.detach().cpu().numpy()[0, 0]
    residual_name = (
        "absolute_residual"
        if cf1.parameterization == cf1.ABSOLUTE_PARAMETERIZATION
        else "dimensionless_residual"
    )
    arrays = {residual_name: residual}
    metadata = {
        "parameterization": cf1.parameterization,
        "residual_array": residual_name,
        "axis_order": ["lambda", "w", "alpha"],
    }
    spacings = cf1.last_geometry_spacings
    if geometry is not None:
        spacings = (float(geometry.delta_s), float(geometry.detector_psize_u))
    if spacings is not None:
        kwargs = dict(delta_s=spacings[0], detector_psize_u=spacings[1])
        with torch.no_grad():
            baseline = cf1.baseline_kernel(**kwargs).cpu().numpy()[0, 0]
            effective = cf1.effective_kernel(**kwargs).cpu().numpy()[0, 0]
        scale = cf1.applied_residual_scale(**kwargs)
        relative = float(np.linalg.norm(scale * residual) / np.linalg.norm(baseline))
        arrays.update(baseline_kernel=baseline, effective_kernel=effective)
        metadata.update(delta_s=spacings[0], detector_psize_u=spacings[1],
                        residual_scale=scale, relative_correction_norm=relative)
        logger.info(
            "CF1 %s: parameterization=%s; applied residual scale=%.8g; "
            "||scale*R||/||K0||=%.8g; effective kernel:\n%s",
            tag,
            cf1.parameterization,
            scale,
            relative,
            np.array2string(effective, precision=8),
        )
    else:
        metadata.update(residual_scale=None, relative_correction_norm=None,
                        geometry_status="Geometry not loaded; effective kernel exported after first use")
    for name, array in arrays.items():
        np.save(destination / f"{tag}_{name}.npy", array)
        with (destination / f"{tag}_{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["lambda_index", "w_index", "alpha_index", "coefficient"])
            writer.writerows((*index, float(array[index])) for index in np.ndindex(array.shape))
    (destination / f"{tag}_parameterization.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info(
        "CF1 %s stored %s:\n%s",
        tag,
        residual_name,
        np.array2string(residual, precision=8),
    )
    return arrays


def _export_cf1_kernel(
    cf1: LearnableCF1Derivative,
    output_dir: Path,
    epoch: int,
    *,
    step: int | None = None,
    previous_step: int | None = None,
) -> None:
    """Export the geometry-independent learned CF1 residual for inspection."""
    destination = output_dir / "learned_cf1"
    destination.mkdir(parents=True, exist_ok=True)
    residual = cf1.residual_kernel.detach().cpu().numpy()
    residual_volume = residual[0, 0, :, :, :]
    residual_center_w = residual_volume[:, cf1.pad_w, :]
    artifact_tag = (
        f"epoch_{epoch:03d}" if step is None else f"step_{int(step):06d}"
    )
    npy_path = destination / f"cf1_residual_{artifact_tag}.npy"
    np.save(npy_path, residual)
    csv_path = destination / f"cf1_residual_{artifact_tag}.csv"
    lambda_offsets = list(range(-cf1.pad_lambda, cf1.pad_lambda + 1))
    w_offsets = list(range(-cf1.pad_w, cf1.pad_w + 1))
    alpha_offsets = list(range(-cf1.pad_alpha, cf1.pad_alpha + 1))
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "w_offset",
                "lambda_offset",
                *[f"alpha_{value:+d}" for value in alpha_offsets],
            ]
        )
        for w_index, w_offset in enumerate(w_offsets):
            for lambda_index, lambda_offset in enumerate(lambda_offsets):
                row = residual_volume[lambda_index, w_index, :]
                writer.writerow(
                    [w_offset, lambda_offset, *[float(value) for value in row]]
                )

    def save_heatmap(
        volume: np.ndarray,
        path: Path,
        title: str,
        colorbar_label: str,
    ) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        color_limit = max(float(np.max(np.abs(volume))), 1.0e-12)
        panel_count = int(volume.shape[1])
        column_count = min(3, panel_count)
        row_count = int(np.ceil(panel_count / column_count))
        figure, axes = plt.subplots(
            row_count,
            column_count,
            squeeze=False,
            figsize=(
                max(5.5, 4.8 * column_count),
                max(4.5, 4.2 * row_count),
            ),
            constrained_layout=True,
        )
        active_axes = []
        image = None
        for w_index, w_offset in enumerate(w_offsets):
            axis = axes.flat[w_index]
            active_axes.append(axis)
            matrix = volume[:, w_index, :]
            image = axis.imshow(
                matrix,
                cmap="coolwarm",
                vmin=-color_limit,
                vmax=color_limit,
                interpolation="nearest",
                aspect="equal",
            )
            axis.set_xticks(range(matrix.shape[1]), labels=alpha_offsets)
            axis.set_yticks(range(matrix.shape[0]), labels=lambda_offsets)
            axis.set_xlabel(r"Detector-column offset $\Delta\alpha$")
            axis.set_ylabel(r"Projection-angle offset $\Delta\lambda$")
            axis.set_title(rf"Detector-row offset $\Delta w={w_offset:+d}$")
            for row_index in range(matrix.shape[0]):
                for column_index in range(matrix.shape[1]):
                    value = float(matrix[row_index, column_index])
                    axis.text(
                        column_index,
                        row_index,
                        f"{value:.{cf1_kernel_decimal_places}e}",
                        horizontalalignment="center",
                        verticalalignment="center",
                        color=(
                            "white"
                            if abs(value) > 0.55 * color_limit
                            else "black"
                        ),
                        fontsize=8,
                    )
        for axis in axes.flat[panel_count:]:
            axis.set_visible(False)
        figure.suptitle(title)
        colorbar = figure.colorbar(image, ax=active_axes, shrink=0.86)
        colorbar.set_label(colorbar_label)
        figure.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(figure)

    heatmap_path = destination / f"cf1_residual_{artifact_tag}_heatmap.png"
    scaled_arrays = _export_scaled_cf1(cf1, destination, artifact_tag)
    if "effective_kernel" in scaled_arrays:
        save_heatmap(
            scaled_arrays["effective_kernel"],
            destination / f"cf1_effective_{artifact_tag}_heatmap.png",
            "Effective CF1 kernel (last used geometry)",
            "Effective CF1 kernel coefficient",
        )
    save_heatmap(
        residual_volume,
        heatmap_path,
        (
            f"Learnable CF1 residual — "
            f"{'epoch ' + str(epoch) if step is None else 'step ' + str(step)}\n"
            f"max |residual| = {np.max(np.abs(residual_volume)):.3e}"
        ),
        (
            "Absolute CF1 residual coefficient"
            if cf1.parameterization == cf1.ABSOLUTE_PARAMETERIZATION
            else "Dimensionless residual R"
        ),
    )

    change_heatmap_path = None
    previous_tag = None
    if step is not None and previous_step is not None and previous_step >= 0:
        previous_tag = f"step_{int(previous_step):06d}"
    elif step is None and epoch > 0:
        previous_tag = f"epoch_{epoch - 1:03d}"
    if previous_tag is not None:
        previous_path = destination / f"cf1_residual_{previous_tag}.npy"
        if previous_path.is_file():
            previous = np.load(previous_path)[0, 0, :, :, :]
            if previous.shape == residual_volume.shape:
                change = residual_volume - previous
                change_heatmap_path = destination / (
                    (
                        f"cf1_residual_change_epoch_{epoch - 1:03d}_to_"
                        f"{epoch:03d}_heatmap.png"
                    )
                    if step is None
                    else (
                        f"cf1_residual_change_{previous_tag}_to_"
                        f"{artifact_tag}_heatmap.png"
                    )
                )
                save_heatmap(
                    change,
                    change_heatmap_path,
                    (
                        f"CF1 residual update — {previous_tag} to {artifact_tag}\n"
                        f"max |change| = {np.max(np.abs(change)):.3e}"
                    ),
                    (
                        "Absolute CF1 residual update"
                        if cf1.parameterization == cf1.ABSOLUTE_PARAMETERIZATION
                        else "Dimensionless residual update"
                    ),
                )
    diagnostics = {
        "parameterization": cf1.parameterization,
        "epoch": int(epoch),
        "global_step": None if step is None else int(step),
        "kernel_size_lambda": int(cf1.kernel_size_lambda),
        "kernel_size_w": int(cf1.kernel_size_w),
        "kernel_size_alpha": int(cf1.kernel_size_alpha),
        "residual_l2_norm": float(np.linalg.norm(residual)),
        "residual_max_abs": float(np.max(np.abs(residual))),
        "residual_mean": float(np.mean(residual)),
        "residual_kernel_axis_order": ["lambda", "w", "alpha"],
        # Preserve the historical 2-D field for consumers that inspect the
        # central detector-row plane, and expose the complete kernel separately.
        "residual_kernel": residual_center_w.tolist(),
        "residual_kernel_3d": residual_volume.tolist(),
        "csv_file": csv_path.name,
        "heatmap_file": heatmap_path.name,
        "change_heatmap_file": (
            change_heatmap_path.name
            if change_heatmap_path is not None
            else None
        ),
    }
    diagnostics.update(json.loads(
        (destination / f"{artifact_tag}_parameterization.json").read_text(encoding="utf-8")
    ))
    (destination / f"cf1_residual_epoch_{epoch:03d}.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    logger.info(
        "%s CF1 residual kernel saved to %s:\n%s",
        f"Epoch {epoch}" if step is None else f"Step {step}",
        csv_path,
        np.array2string(
            residual_volume,
            precision=8,
            suppress_small=False,
            max_line_width=160,
        ),
    )


def _export_applied_evaluation_components(
    cf1: torch.nn.Module,
    cf345: CF345MergedModule,
    geometry: Any,
    output_dir: Path,
    case_name: str,
) -> Path:
    """Export the geometry-specific CF1 kernel and CF4 window actually used."""
    safe_case_name = "".join(
        character if character.isalnum() or character in "-_." else "_"
        for character in str(case_name).strip()
    ) or "case"
    destination = output_dir / "applied_components" / safe_case_name
    destination.mkdir(parents=True, exist_ok=True)
    print(
        "[evaluation components] Exporting applied CF1/CF4 visualizations to: "
        f"{destination.resolve()}",
        flush=True,
    )

    if isinstance(cf1, LearnableCF1Derivative):
        _export_scaled_cf1(cf1, destination, "applied_cf1", geometry)
        with torch.no_grad():
            cf1_kernel = cf1.effective_kernel(
                geometry=geometry,
                device=cf1.residual_kernel.device,
                dtype=torch.float32,
            )[0, 0].detach().cpu().numpy()
        cf1_mode = "learnable"
        lambda_offsets = list(range(-cf1.pad_lambda, cf1.pad_lambda + 1))
        w_offsets = list(range(-cf1.pad_w, cf1.pad_w + 1))
        alpha_offsets = list(range(-cf1.pad_alpha, cf1.pad_alpha + 1))
    else:
        delta_s = float(geometry.delta_s)
        detector_psize_u = float(geometry.detector_psize_u)
        cf1_kernel = np.zeros((2, 1, 2), dtype=np.float32)
        cf1_kernel[1, 0, 0] = +0.5 / delta_s - 0.5 / detector_psize_u
        cf1_kernel[0, 0, 0] = -0.5 / delta_s - 0.5 / detector_psize_u
        cf1_kernel[1, 0, 1] = +0.5 / delta_s + 0.5 / detector_psize_u
        cf1_kernel[0, 0, 1] = -0.5 / delta_s + 0.5 / detector_psize_u
        cf1_mode = "fixed"
        lambda_offsets, w_offsets, alpha_offsets = [0, 1], [0], [0, 1]

    np.save(destination / "applied_cf1_kernel.npy", cf1_kernel)
    with (destination / "applied_cf1_kernel.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["w_offset", "lambda_offset", *[f"alpha_{v:+d}" for v in alpha_offsets]]
        )
        for w_index, w_offset in enumerate(w_offsets):
            for lambda_index, lambda_offset in enumerate(lambda_offsets):
                writer.writerow(
                    [
                        w_offset,
                        lambda_offset,
                        *[float(v) for v in cf1_kernel[lambda_index, w_index]],
                    ]
                )

    cf4_length = 2 * int(len(geometry.cf1_col_coords)) - 1
    if cf4_length < 2:
        raise ValueError("CF4 window export requires at least two detector columns")
    applied_window = cf345.learnable_hilbert_window
    with torch.no_grad():
        if applied_window is None:
            cf4_full = _build_frequency_window(
                cf345.filter_name,
                cf4_length,
                dtype=torch.float32,
                device=torch.device("cpu"),
            )
            cf4_mode = "fixed"
        else:
            cf4_full = applied_window(
                cf4_length, device=torch.device("cpu"), dtype=torch.float32
            )
            cf4_mode = "learnable"
    cf4_positive = cf4_full[: cf4_length // 2 + 1].detach().cpu().numpy()
    cf4_frequency = np.linspace(
        0.0, 1.0, cf4_positive.size, dtype=np.float32
    )
    np.savez(
        destination / "applied_cf4_window.npz",
        frequency_normalized=cf4_frequency,
        window_gain=cf4_positive,
        full_fft_order_window=cf4_full.detach().cpu().numpy(),
    )
    with (destination / "applied_cf4_window.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["frequency_normalized", "window_gain"])
        writer.writerows(zip(cf4_frequency, cf4_positive))

    _plot_applied_evaluation_components(
        destination,
        cf1_kernel,
        lambda_offsets,
        w_offsets,
        alpha_offsets,
        cf1_mode,
        cf4_frequency,
        cf4_positive,
        cf4_mode,
        cf345.filter_name,
    )
    manifest = {
        "case_name": str(case_name),
        "cf1_mode": cf1_mode,
        "cf1_kernel_shape_lambda_w_alpha": list(cf1_kernel.shape),
        "cf1_delta_s": float(geometry.delta_s),
        "cf1_detector_psize_u": float(geometry.detector_psize_u),
        "cf1_kernel_npy": "applied_cf1_kernel.npy",
        "cf1_kernel_csv": "applied_cf1_kernel.csv",
        "cf1_kernel_plot": "applied_cf1_kernel.png",
        "cf4_mode": cf4_mode,
        "cf4_fixed_filter_name": cf345.filter_name if cf4_mode == "fixed" else None,
        "cf4_fft_window_length": int(cf4_length),
        "cf4_window_npz": "applied_cf4_window.npz",
        "cf4_window_csv": "applied_cf4_window.csv",
        "cf4_window_plot": "applied_cf4_window.png",
    }
    if isinstance(cf1, LearnableCF1Derivative):
        manifest["cf1_parameterization_metadata"] = "applied_cf1_parameterization.json"
        residual_label = (
            "absolute_residual"
            if cf1.parameterization == cf1.ABSOLUTE_PARAMETERIZATION
            else "dimensionless_residual"
        )
        manifest["cf1_residual_npy"] = f"applied_cf1_{residual_label}.npy"
        manifest["cf1_residual_csv"] = f"applied_cf1_{residual_label}.csv"
    (destination / "applied_components.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    logger.info("Applied evaluation CF1/CF4 components saved to %s", destination)
    return destination


def _plot_applied_evaluation_components(
    destination: Path,
    cf1_kernel: np.ndarray,
    lambda_offsets: list[int],
    w_offsets: list[int],
    alpha_offsets: list[int],
    cf1_mode: str,
    cf4_frequency: np.ndarray,
    cf4_window: np.ndarray,
    cf4_mode: str,
    fixed_filter_name: str,
) -> None:
    """Create human-readable plots of the exact evaluation components."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    color_limit = max(float(np.max(np.abs(cf1_kernel))), 1.0e-12)
    panel_count = int(cf1_kernel.shape[1])
    column_count = min(3, panel_count)
    row_count = int(np.ceil(panel_count / column_count))
    figure, axes = plt.subplots(
        row_count,
        column_count,
        squeeze=False,
        figsize=(max(5.5, 4.8 * column_count), max(4.5, 4.2 * row_count)),
        constrained_layout=True,
    )
    active_axes = []
    image = None
    for w_index, w_offset in enumerate(w_offsets):
        axis = axes.flat[w_index]
        active_axes.append(axis)
        matrix = cf1_kernel[:, w_index, :]
        image = axis.imshow(
            matrix,
            cmap="coolwarm",
            vmin=-color_limit,
            vmax=color_limit,
            interpolation="nearest",
            aspect="equal",
        )
        axis.set_xticks(range(len(alpha_offsets)), labels=alpha_offsets)
        axis.set_yticks(range(len(lambda_offsets)), labels=lambda_offsets)
        axis.set_xlabel(r"Detector-column offset $\Delta\alpha$")
        axis.set_ylabel(r"Projection-angle offset $\Delta\lambda$")
        axis.set_title(rf"Detector-row offset $\Delta w={w_offset:+d}$")
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                value = float(matrix[row_index, column_index])
                axis.text(
                    column_index,
                    row_index,
                    f"{value:.{cf1_kernel_decimal_places}e}",
                    ha="center",
                    va="center",
                    color="white" if abs(value) > 0.55 * color_limit else "black",
                    fontsize=8,
                )
    for axis in axes.flat[panel_count:]:
        axis.set_visible(False)
    figure.suptitle(f"Applied {cf1_mode} CF1 derivative kernel")
    figure.colorbar(image, ax=active_axes, shrink=0.86).set_label(
        "CF1 kernel coefficient"
    )
    figure.savefig(
        destination / "applied_cf1_kernel.png", dpi=300, bbox_inches="tight"
    )
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    axis.plot(cf4_frequency, cf4_window, linewidth=2)
    label = (
        "learnable CF4"
        if cf4_mode == "learnable"
        else f"fixed CF4: {fixed_filter_name}"
    )
    axis.set(
        xlabel="Normalized absolute frequency (Nyquist = 1)",
        ylabel="Window gain",
        title=f"Applied {label} Hilbert-filter window",
    )
    axis.grid(True, alpha=0.3)
    figure.savefig(
        destination / "applied_cf4_window.png", dpi=300, bbox_inches="tight"
    )
    plt.close(figure)


def _save_step_artifacts(
    *,
    args: argparse.Namespace,
    window: LearnableHilbertWindow,
    cf1: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    output_dir: Path,
    checkpoint_dir: Path,
    epoch_index: int,
    case_index: int,
    resume_z_start: int,
    global_step: int,
    history: list[dict[str, Any]],
) -> Path:
    """Refresh the latest checkpoint and diagnostics after a z-chunk step."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    _export_window(
        window,
        output_dir,
        epoch_index + 1,
        args.plot_window,
        dense_samples=args.filter_loss_samples,
        lambda_curvature=args.lambda_curvature,
        step=global_step,
    )
    if isinstance(cf1, LearnableCF1Derivative):
        previous_step = global_step - int(args.step_output_interval)
        _export_cf1_kernel(
            cf1,
            output_dir,
            epoch_index + 1,
            step=global_step,
            previous_step=(previous_step if previous_step >= 0 else None),
        )
    _save_training_history(history, output_dir)
    _plot_loss_history(
        history,
        output_dir,
        use_mse=args.use_mse,
        use_l1=args.use_l1,
        use_ssim=args.use_ssim,
        use_eagle=args.use_eagle,
        use_reg_loss=args.use_reg_loss,
    )
    checkpoint = _training_checkpoint(
        args,
        window,
        optimizer,
        epoch_index,
        history,
        extra={
            "checkpoint_kind": "step",
            "global_step": int(global_step),
            "resume_epoch": int(epoch_index),
            "resume_case_index": int(case_index),
            "resume_z_start": int(resume_z_start),
        },
        cf1=cf1,
    )
    checkpoint_path = checkpoint_dir / "filter_adapter_latest.pt"
    torch.save(checkpoint, checkpoint_path)
    logger.info(
        "Refreshed latest checkpoint at step %d and saved loss curve, "
        "learnable filter, and CF1 artifacts to %s",
        global_step,
        output_dir,
    )
    return checkpoint_path


def _image_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    args: argparse.Namespace,
    eagle_loss: Eagle_Loss | None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if args.loss_hu_min is not None or args.loss_hu_max is not None:
        low = -float("inf") if args.loss_hu_min is None else args.loss_hu_min
        high = float("inf") if args.loss_hu_max is None else args.loss_hu_max
        prediction_loss = prediction.clamp(low, high)
        target_loss = target.clamp(low, high)
    else:
        prediction_loss, target_loss = prediction, target
    evaluation_mask = None
    structural_prediction = prediction_loss
    if args.use_circular_fov_loss:
        height, width = map(int, prediction_loss.shape[-2:])
        diameter = float(args.circular_fov_diameter)
        if diameter <= 0:
            raise ValueError("loss.circular_fov_diameter must be positive")
        if diameter > min(height, width):
            raise ValueError(
                f"loss.circular_fov_diameter={diameter:g} exceeds image "
                f"size {height}x{width}"
            )
        center_y = (height - 1) / 2.0
        center_x = (width - 1) / 2.0
        yy = torch.arange(height, device=prediction.device, dtype=prediction.dtype)
        xx = torch.arange(width, device=prediction.device, dtype=prediction.dtype)
        evaluation_mask = (
            (yy[:, None] - center_y).square()
            + (xx[None, :] - center_x).square()
            <= (diameter / 2.0) ** 2
        )
        if not torch.any(evaluation_mask):
            raise ValueError(
                "loss.circular_fov_diameter selects no image pixels"
            )
        expanded_mask = evaluation_mask.unsqueeze(0).expand_as(prediction_loss)
        prediction_values = prediction_loss.masked_select(expanded_mask)
        target_values = target_loss.masked_select(expanded_mask)
        structural_prediction = torch.where(
            expanded_mask, prediction_loss, target_loss.detach()
        )
    else:
        prediction_values, target_values = prediction_loss, target_loss
    zero = prediction.new_zeros(())
    terms = {
        "mse": F.mse_loss(prediction_values, target_values) if args.use_mse else zero,
        "l1": F.l1_loss(prediction_values, target_values) if args.use_l1 else zero,
        "ssim": (
            _ssim_loss(
                structural_prediction,
                target_loss,
                args.ssim_data_range,
                evaluation_mask=evaluation_mask,
            )
            if args.use_ssim
            else zero
        ),
        "eagle": (
            eagle_loss(structural_prediction[:, None], target_loss[:, None])
            if args.use_eagle
            else zero
        ),
    }
    total = sum(
        getattr(args, f"lambda_{name}") * value for name, value in terms.items()
    )
    return total, terms


def _evaluate_filter(
    args: argparse.Namespace,
    cases: list[dict[str, Any]],
    window: LearnableHilbertWindow,
    cf1: DifferentiableCF1Curve,
    cf345: CF345MergedModule,
    backprojector: KatsevichBackprojectionGPU,
    output_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    *,
    epoch: int,
    export_window: bool,
    global_step: int | None = None,
    data_cache: SupervisedDataCache | None = None,
) -> dict[str, float]:
    if export_window:
        _export_window(
            window, output_dir, epoch, args.plot_window,
            dense_samples=args.filter_loss_samples,
            lambda_curvature=args.lambda_curvature,
        )
    was_training = window.training
    window.eval()
    eagle_loss = (
        Eagle_Loss(
            patch_size=args.eagle_patch_size,
            cutoff=args.eagle_cutoff,
            cpu=device.type != "cuda",
        ).to(device).eval()
        if args.use_eagle
        else None
    )
    totals = {"mse": 0.0, "l1": 0.0, "ssim": 0.0, "eagle": 0.0}
    count = 0
    with torch.no_grad():
        for case_index, case in enumerate(cases, 1):
            case_name = str(case["patient_id"]).strip()
            print(
                f"[validation {case_index}/{len(cases)}] "
                f"Loading data and geometry: {case_name}",
                flush=True,
            )
            projection, target_images, geometry = _load_supervised_case_data(
                args, case, data_cache
            )
            if args.evaluate_only:
                _export_applied_evaluation_components(
                    cf1,
                    cf345,
                    geometry,
                    output_dir,
                    case_name,
                )
            print(
                f"[validation {case_index}/{len(cases)}] "
                f"Starting reconstruction: {case_name}",
                flush=True,
            )
            selected = case.get("slice_indices")
            range_start, range_stop = slice_bounds(case, len(target_images))
            if "slice_range" in case:
                selected = list(range(range_start, range_stop))
            if selected is not None and any(
                index >= len(target_images) for index in selected
            ):
                raise ValueError(
                    f"Validation slice_indices exceed {case_name}'s "
                    f"{len(target_images)} slices"
                )
            sinogram = torch.as_tensor(projection, device="cpu", dtype=dtype)
            resources = None
            if args.evaluate_only:
                artifact_tag = (
                    f"epoch_{epoch:03d}" if global_step is None
                    else f"step_{int(global_step):06d}"
                )
                resources = InferenceResources(
                    output_dir / case_name / artifact_tag / "adapted_filter_report",
                    device,
                    dict(patient_id=case_name, dose=case.get("dose", ""),
                         learnable_cf1_enabled=isinstance(cf1, LearnableCF1Derivative),
                         learnable_cf4_enabled=_use_learnable_cf4(args),
                         dtype=str(dtype), sinogram_shape=tuple(sinogram.shape),
                         cf_batch_size=args.cf_batch_size, z_chunk_size=args.z_chunk_size,
                         stream_filtering=args.stream_filtering,
                         selected_slice_indices=selected),
                )
            with resources.measure("cf_filtering_sec") if resources else nullcontext():
                if args.stream_filtering:
                    filtered, td_mask, filtered_provider = _prepare_stream_filtering(
                        sinogram, geometry, cf1, cf345, args.cf_batch_size,
                        device, dtype,
                    )
                else:
                    filtered, td_mask = _filter_projections(
                        sinogram, geometry, cf1, cf345, args.cf_batch_size,
                        device, dtype,
                    )
                    filtered_provider = None
            target_volume = target_images
            predictions: list[np.ndarray] = []
            targets: list[np.ndarray] = []
            ranges = (
                [(index, index + 1) for index in selected]
                if selected is not None and "slice_range" not in case
                else [
                    (start, min(start + args.z_chunk_size, range_stop))
                    for start in range(range_start, range_stop, args.z_chunk_size)
                ]
            )
            for z_start, z_end in ranges:
                with resources.measure("backprojection_and_hu_sec") if resources else nullcontext():
                    prediction = _backproject_z_chunk(
                        filtered,
                        geometry,
                        backprojector,
                        td_mask,
                        z_start,
                        z_end,
                        device,
                        dtype,
                        args.hu_calibration,
                        filtered_provider=filtered_provider,
                        **_case_calibration_kwargs(args, case),
                    )
                target = torch.as_tensor(
                    target_volume[z_start:z_end], device=device, dtype=dtype
                )
                _, terms = _image_losses(prediction, target, args, eagle_loss)
                slice_count = z_end - z_start
                for name, value in terms.items():
                    totals[name] += slice_count * float(value.item())
                count += slice_count
                predictions.append(prediction.cpu().numpy().astype(np.float32))
                targets.append(target.cpu().numpy().astype(np.float32))
                del prediction, target, terms, _, value
            if resources:
                resources.write(
                    "success", recon_num=sum(p.shape[0] for p in predictions),
                    volume_shape_zyx=(
                        sum(p.shape[0] for p in predictions), *predictions[0].shape[1:]
                    ),
                )
            save_filter_case_diagnostics(
                output_dir / case_name,
                epoch,
                np.concatenate(predictions),
                np.concatenate(targets),
                global_step=global_step,
            )
            if selected is not None:
                artifact_tag = (
                    f"epoch_{epoch:03d}"
                    if global_step is None
                    else f"step_{int(global_step):06d}"
                )
                index_path = (
                    output_dir
                    / case_name
                    / artifact_tag
                    / "global_slice_indices.json"
                )
                index_path.write_text(json.dumps(selected), encoding="utf-8")
            del filtered, td_mask, sinogram, filtered_provider
            torch.cuda.empty_cache()
    window.train(was_training)
    divisor = max(count, 1)
    metrics = {name: value / divisor for name, value in totals.items()}
    metrics["loss"] = sum(
        getattr(args, f"lambda_{name}") * value for name, value in metrics.items()
    )
    return metrics


def _detached_numbers(values: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(value.detach().cpu()) if torch.is_tensor(value) else float(value)
        for key, value in values.items()
    }


def _serializable_per_slice(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            key: (
                float(value.detach().cpu())
                if torch.is_tensor(value)
                else value
            )
            for key, value in row.items()
        }
        for row in rows
    ]


def _write_task_metrics(
    output_dir: Path,
    *,
    name: str,
    epoch: int,
    metrics: dict[str, Any],
    relative_metrics: dict[str, Any] | None,
    per_slice: list[dict[str, Any]],
) -> dict[str, Any]:
    metrics_dir = output_dir / "task_metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    aggregate = {
        "name": name,
        "epoch": epoch,
        **_detached_numbers(metrics),
        **{
            f"relative_{key}": value
            for key, value in _detached_numbers(relative_metrics or {}).items()
        },
    }
    rows = _serializable_per_slice(per_slice)
    (metrics_dir / f"{name}_aggregate.json").write_text(
        json.dumps(aggregate, indent=2), encoding="utf-8"
    )
    with (metrics_dir / f"{name}_aggregate.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(aggregate))
        writer.writeheader()
        writer.writerow(aggregate)
    fieldnames = sorted({key for row in rows for key in row})
    with (metrics_dir / f"{name}_per_slice.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return aggregate


def _write_task_history(history: list[dict[str, Any]], output_dir: Path) -> None:
    (output_dir / "task_training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    fieldnames = sorted({key for row in history for key in row})
    with (output_dir / "task_training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
    if not history:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    required = {
        "relative_contrast_cnr",
        "relative_sharpness_score",
        "relative_denoising_sd",
    }
    if not all(required <= set(row) for row in history):
        return
    cnr = [row["relative_contrast_cnr"] for row in history]
    ctf = [row["relative_sharpness_score"] for row in history]
    noise = [row["relative_denoising_sd"] for row in history]
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, x, y, labels in (
        (axes[0], cnr, ctf, ("Relative CNR", "Relative CTF")),
        (axes[1], cnr, noise, ("Relative CNR", "Relative noise SD")),
        (axes[2], ctf, noise, ("Relative CTF", "Relative noise SD")),
    ):
        ax.plot(x, y, marker="o")
        for epoch, x_value, y_value in zip(epochs, x, y):
            ax.annotate(str(epoch), (x_value, y_value), fontsize=8)
        ax.set(xlabel=labels[0], ylabel=labels[1])
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "task_tradeoff.png", dpi=200)
    plt.close(fig)


def _save_task_roi_previews(
    geometry_images: np.ndarray,
    roi_config: list[dict[str, Any]],
    output_dir: Path,
    *,
    hu_min: float | None,
    hu_max: float | None,
) -> None:
    """Save configured crops from geometry images before reconstruction training."""
    volume = np.asarray(geometry_images, dtype=np.float32)
    if volume.ndim != 3:
        raise ValueError(
            f"Geometry image volume must have shape (z, y, x), got {volume.shape}"
        )
    preview_dir = output_dir / "roi_previews_before_training"
    preview_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save_crop(
        image: np.ndarray,
        box: tuple[int, int, int, int],
        *,
        mode: str,
        roi_index: int,
        slice_index: int,
        label: str,
    ) -> None:
        x, y, width, height = box
        if x < 0 or y < 0 or x + width > image.shape[1] or y + height > image.shape[0]:
            raise ValueError(
                f"{mode} {label} ROI {box} exceeds geometry image shape {image.shape}"
            )
        crop = np.asarray(image[y : y + height, x : x + width], dtype=np.float32)
        stem = f"{mode}_roi_{roi_index:02d}_slice_{slice_index:04d}_{label}"
        np.save(preview_dir / f"{stem}.npy", crop)
        if hu_min is None:
            display_min = float(np.percentile(crop, 1.0))
            display_max = float(np.percentile(crop, 99.0))
            if display_max <= display_min:
                display_min, display_max = float(crop.min()), float(crop.max() + 1.0)
        else:
            display_min, display_max = float(hu_min), float(hu_max)
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(crop, cmap="gray", vmin=display_min, vmax=display_max)
        ax.set_title(f"{mode} | slice {slice_index} | {label}")
        ax.axis("off")
        fig.tight_layout(pad=0.2)
        fig.savefig(preview_dir / f"{stem}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        manifest.append(
            {
                "mode": mode,
                "roi_index": roi_index,
                "slice_index": slice_index,
                "label": label,
                "xywh": [x, y, width, height],
                "png": f"{stem}.png",
                "npy": f"{stem}.npy",
                "display_hu_min": display_min,
                "display_hu_max": display_max,
            }
        )

    for roi_index, roi in enumerate(roi_config):
        for slice_index in roi["slice_indices"]:
            if slice_index >= len(volume):
                raise ValueError(
                    f"ROI slice {slice_index} exceeds geometry image depth {len(volume)}"
                )
            image = volume[slice_index]
            save_crop(
                image,
                roi["roi"],
                mode=roi["mode"],
                roi_index=roi_index,
                slice_index=slice_index,
                label="primary",
            )
            if roi["mode"] == "contrast":
                for background_index, box in enumerate(roi["background_rois"]):
                    save_crop(
                        image,
                        box,
                        mode=roi["mode"],
                        roi_index=roi_index,
                        slice_index=slice_index,
                        label=f"background_{background_index:02d}",
                    )
    (preview_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def _task_td_mask(geometry, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return _build_td_mask(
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


def _reconstruct_task_slices(
    args: argparse.Namespace,
    case: dict[str, Any],
    slice_indices: list[int],
    sinogram: torch.Tensor,
    geometry,
    cf1: DifferentiableCF1Curve,
    cf345: CF345MergedModule,
    backprojector: KatsevichBackprojectionGPU,
    td_mask: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if any(index >= len(geometry.z_coord) for index in slice_indices):
        raise ValueError(
            f"Task slice index exceeds reconstruction depth {len(geometry.z_coord)}"
        )
    if args.stream_filtering:
        filtered = torch.empty(0, device=device, dtype=dtype)
        provider = lambda start, end: _filter_projection_range(
            sinogram,
            geometry,
            cf1,
            cf345,
            start,
            end,
            args.cf_batch_size,
            device,
            dtype,
        )
    else:
        filtered, rebuilt_mask = _filter_projections(
            sinogram,
            geometry,
            cf1,
            cf345,
            args.cf_batch_size,
            device,
            dtype,
        )
        td_mask = rebuilt_mask
        provider = None
    reconstructed = [
        _backproject_z_chunk(
            filtered,
            geometry,
            backprojector,
            td_mask,
            index,
            index + 1,
            device,
            dtype,
            args.hu_calibration,
            filtered_provider=provider,
            **_case_calibration_kwargs(args, case),
        )
        for index in slice_indices
    ]
    return torch.cat(reconstructed, dim=0)


def _build_task_loss(args: argparse.Namespace) -> TaskBasedFilterLoss:
    return TaskBasedFilterLoss(
        args.task_roi,
        args.task_targets,
        mode=args.task_mode,
        primary_weight=args.task_primary_weight,
        constraint_weight=args.task_constraint_weight,
        hu_anchor_weight=args.task_hu_anchor_weight,
        hu_anchor_scale=args.task_hu_anchor_scale,
        eps=args.task_eps,
    )


def _train_task_filter(args: argparse.Namespace) -> None:
    """Train one cached phantom scan with reference-free task constraints."""
    if not torch.cuda.is_available():
        raise RuntimeError("Reference-free filter training requires a CUDA GPU")
    device, dtype = torch.device(f"cuda:{args.gpu_id}"), torch.float32
    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "ckpt"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    window, source_checkpoint = _load_window(args, device)
    cf1 = _load_cf1(args, device, source_checkpoint).eval()
    cf345 = CF345MergedModule(
        filter_name=args.filter_name,
        cf5_col_chunk=args.cf5_col_chunk,
        dtype=dtype,
        learnable_hilbert_window=(
            window if _use_learnable_cf4(args) else None
        ),
    ).to(device).eval()
    backprojector = KatsevichBackprojectionGPU(
        backproject_lambda_chunk_size=args.backproject_lambda_chunk_size,
        lambda_range_method=args.lambda_range_method,
    ).to(device).eval()
    _configure_trainable_reconstruction_modules(
        [cf1, cf345, backprojector], window, cf1, args
    )
    task_loss = _build_task_loss(args).to(device)
    slice_indices = task_loss.required_slice_indices
    case = args.task_data[0]

    # Projection and geometry image data are loaded exactly once. Reference pixels
    # are used only for optional ROI previews and are never used as training targets.
    geometry_options = case.get("geometry", {})
    loaded = load_reconstruction_scan(
        proj_folder=str(case["proj"]),
        img_folder=case.get("geometry_img"),
        reverse_projection_order=bool(
            case.get("reverse_projection_order", args.reverse_projection_order)
        ),
        projection_downsample_factor=args.projection_downsample_factor,
        **geometry_options,
    )
    projection, geometry = loaded.sinogram, loaded.geometry
    if args.task_save_roi_previews:
        if loaded.reference_images is None:
            logger.warning(
                "ROI previews were requested, but manual geometry has no geometry image volume"
            )
        else:
            _save_task_roi_previews(
                loaded.reference_images,
                task_loss.rois,
                output_dir,
                hu_min=args.task_roi_preview_hu_min,
                hu_max=args.task_roi_preview_hu_max,
            )
            logger.info(
                "Saved pre-training ROI previews to %s",
                output_dir / "roi_previews_before_training",
            )
    del loaded
    _apply_geometry_overrides(geometry, args.geometry_config, args.detector_mode)
    if args.evaluate_only:
        _export_applied_evaluation_components(
            cf1,
            cf345,
            geometry,
            output_dir,
            str(case["patient_id"]),
        )
    sinogram = torch.as_tensor(projection, device="cpu", dtype=dtype)
    td_mask = _task_td_mask(geometry, device, dtype)

    saved_knots = window.raw_freq_knots.detach().clone()
    saved_filter_name = window.initial_filter_name
    with torch.no_grad():
        window.raw_freq_knots.zero_()
        window.initial_filter_name = "none"
        baseline_images = _reconstruct_task_slices(
            args,
            case,
            slice_indices,
            sinogram,
            geometry,
            cf1,
            cf345,
            backprojector,
            td_mask,
            device,
            dtype,
        )
        baseline_metrics, baseline_rows = task_loss.compute_metrics(
            baseline_images, slice_indices
        )
        task_loss.set_baseline(baseline_metrics)
        if _use_learnable_cf4(args):
            _export_window(
                window, output_dir, 0, args.plot_window,
                dense_samples=args.filter_loss_samples,
                lambda_curvature=args.lambda_curvature,
            )
        window.raw_freq_knots.copy_(saved_knots)
        window.initial_filter_name = saved_filter_name
    baseline_numbers = _write_task_metrics(
        output_dir,
        name="baseline",
        epoch=0,
        metrics=baseline_metrics,
        relative_metrics={key: value.new_ones(()) for key, value in baseline_metrics.items()},
        per_slice=baseline_rows,
    )
    save_task_reconstruction(
        output_dir / str(case["patient_id"]),
        0,
        baseline_images.cpu().numpy().astype(np.float32),
        slice_indices,
    )
    del baseline_images

    if args.evaluate_only:
        with torch.no_grad():
            images = _reconstruct_task_slices(
                args,
                case,
                slice_indices,
                sinogram,
                geometry,
                cf1,
                cf345,
                backprojector,
                td_mask,
                device,
                dtype,
            )
            result = task_loss(images, slice_indices)
        _write_task_metrics(
            output_dir,
            name="evaluation",
            epoch=int(source_checkpoint.get("epoch", 0)) if source_checkpoint else 0,
            metrics=result["metrics"],
            relative_metrics=result["relative_metrics"],
            per_slice=result["per_slice"],
        )
        save_task_reconstruction(
            output_dir / str(case["patient_id"]),
            int(source_checkpoint.get("epoch", 0)) if source_checkpoint else 0,
            images.cpu().numpy().astype(np.float32),
            slice_indices,
        )
        return

    optimizer = _build_optimizer(window, args, cf1)
    start_epoch, history = _restore_optimizer(source_checkpoint, optimizer, args)
    global_step = int(args.global_step)
    resume_case_index = int(args.resume_case_index)
    best_score = float(source_checkpoint.get("best_primary_score", "-inf")) if source_checkpoint else float("-inf")
    best_epoch = int(source_checkpoint.get("best_epoch", 0)) if source_checkpoint else 0
    (output_dir / "resolved_config.json").write_text(
        json.dumps(vars(args), indent=2), encoding="utf-8"
    )
    (
        convergence_history,
        convergence_checks,
        previous_epoch_response,
    ) = _initialize_filter_convergence(args, window, output_dir)
    for epoch in range(start_epoch, args.epochs):
        optimizer.zero_grad(set_to_none=True)
        knots_before = window.raw_freq_knots.detach().clone()
        images = _reconstruct_task_slices(
            args,
            case,
            slice_indices,
            sinogram,
            geometry,
            cf1,
            cf345,
            backprojector,
            td_mask,
            device,
            dtype,
        )
        training_result = task_loss(images, slice_indices)
        loss_base = training_result["loss"]
        loss_curvature, _, _ = dense_window_curvature(
            window, args.filter_loss_samples
        )
        loss_total = loss_base + args.lambda_curvature * loss_curvature
        curvature_gradient = torch.autograd.grad(
            loss_curvature,
            window.raw_freq_knots,
            retain_graph=True,
        )[0]
        loss_total.backward()
        gradient = window.raw_freq_knots.grad
        if gradient is None:
            raise RuntimeError("No gradient reached the adaptive filter")
        if not torch.isfinite(gradient).all():
            raise RuntimeError("A non-finite gradient reached the adaptive filter")
        if not torch.any(gradient.abs() > 0):
            loss_value = float(loss_total.detach())
            if loss_value <= 1.0e-12:
                logger.info(
                    "Task loss is already zero at epoch %d; all configured task "
                    "targets are satisfied, so training is stopping normally.",
                    epoch + 1,
                )
                del images, training_result
                torch.cuda.empty_cache()
                break
            raise RuntimeError(
                "A zero gradient reached the adaptive filter while task loss "
                f"remained positive ({loss_value:.6g})"
            )
        weighted_curvature_gradient = args.lambda_curvature * curvature_gradient
        base_gradient = gradient.detach() - weighted_curvature_gradient.detach()
        base_gradient_norm = float(base_gradient.norm())
        curvature_gradient_norm = float(curvature_gradient.detach().norm())
        weighted_curvature_gradient_norm = float(
            weighted_curvature_gradient.detach().norm()
        )
        gradient_norm_before_clip = float(gradient.detach().norm())
        denominator = base_gradient.norm() * weighted_curvature_gradient.detach().norm()
        curvature_base_gradient_cosine = (
            float(
                torch.dot(
                    base_gradient.reshape(-1),
                    weighted_curvature_gradient.detach().reshape(-1),
                )
                / denominator
            )
            if float(denominator) > 0.0
            else 0.0
        )
        if args.gradient_clip is not None:
            torch.nn.utils.clip_grad_norm_([window.raw_freq_knots], args.gradient_clip)
        gradient_norm_after_clip = float(gradient.detach().norm())
        optimizer.step()
        if not torch.any(window.raw_freq_knots.detach() != knots_before):
            raise RuntimeError("Optimizer step did not change the adaptive filter")

        del images, training_result, loss_base, loss_curvature, loss_total
        with torch.no_grad():
            images = _reconstruct_task_slices(
                args,
                case,
                slice_indices,
                sinogram,
                geometry,
                cf1,
                cf345,
                backprojector,
                td_mask,
                device,
                dtype,
            )
            result = task_loss(images, slice_indices)
            loss_curvature, max_curvature, _ = dense_window_curvature(
                window, args.filter_loss_samples
            )
            loss_base = result["loss"]
            loss_total = loss_base + args.lambda_curvature * loss_curvature

        metric_numbers = _detached_numbers(result["metrics"])
        relative_numbers = _detached_numbers(result["relative_metrics"])
        component_numbers = _detached_numbers(result.get("loss_components", {}))
        score = float(result["primary_score"].detach())
        record = {
            "epoch": epoch + 1,
            "mode": args.task_mode,
            "loss": float(loss_total),
            "loss_total": float(loss_total),
            "loss_base": float(loss_base),
            "loss_curvature": float(loss_curvature),
            "loss_weighted_curvature": float(
                args.lambda_curvature * loss_curvature
            ),
            "weighted_curvature_to_base_loss_ratio": (
                float(args.lambda_curvature * loss_curvature / loss_base)
                if float(loss_base) > 0.0
                else 0.0
            ),
            "lambda_curvature": float(args.lambda_curvature),
            "max_abs_curvature": float(max_curvature),
            "dense_frequency_response_file": (
                f"learned_hilbert_window/learned_hilbert_window_{epoch + 1}.csv"
            ),
            "loss_primary": float(result["loss_primary"].detach()),
            "loss_constraints": float(result["loss_constraints"].detach()),
            "loss_hu_anchor": float(result["loss_hu_anchor"].detach()),
            "primary_score": score,
            "relative_sharpness_score": float(
                result["relative_sharpness_score"].detach()
            ),
            "constraints_satisfied": bool(result["constraints_satisfied"]),
            "targets_satisfied": bool(result["targets_satisfied"]),
            "gradient_norm": gradient_norm_before_clip,
            "gradient_norm_before_clip": gradient_norm_before_clip,
            "gradient_norm_after_clip": gradient_norm_after_clip,
            "base_gradient_norm": base_gradient_norm,
            "curvature_gradient_norm": curvature_gradient_norm,
            "weighted_curvature_gradient_norm": weighted_curvature_gradient_norm,
            "weighted_curvature_to_base_gradient_ratio": (
                weighted_curvature_gradient_norm / base_gradient_norm
                if base_gradient_norm > 0.0
                else 0.0
            ),
            "curvature_base_gradient_cosine": curvature_base_gradient_cosine,
            **metric_numbers,
            **{f"relative_{key}": value for key, value in relative_numbers.items()},
            **{f"loss_{key}": value for key, value in component_numbers.items()},
        }
        history.append(record)
        _write_task_history(history, output_dir)
        _write_task_metrics(
            output_dir,
            name=f"epoch_{epoch + 1:03d}",
            epoch=epoch + 1,
            metrics=result["metrics"],
            relative_metrics=result["relative_metrics"],
            per_slice=result["per_slice"],
        )
        save_task_reconstruction(
            output_dir / str(case["patient_id"]),
            epoch + 1,
            images.detach().cpu().numpy().astype(np.float32),
            slice_indices,
        )
        _export_window(
            window, output_dir, epoch + 1, args.plot_window,
            dense_samples=args.filter_loss_samples,
            lambda_curvature=args.lambda_curvature,
        )
        is_best = bool(result["constraints_satisfied"]) and score > best_score
        if is_best:
            best_score, best_epoch = score, epoch + 1
        (
            filter_converged,
            convergence_checks,
            previous_epoch_response,
        ) = _update_filter_convergence(
            args,
            window,
            output_dir,
            epoch + 1,
            convergence_history,
            convergence_checks,
            previous_epoch_response,
        )
        extra = {
            "task_baseline_metrics": baseline_numbers,
            "best_primary_score": best_score,
            "best_epoch": best_epoch,
        }
        checkpoint = _training_checkpoint(
            args, window, optimizer, epoch + 1, history, extra=extra, cf1=cf1
        )
        torch.save(checkpoint, checkpoint_dir / "filter_adapter_latest.pt")
        if is_best:
            torch.save(checkpoint, checkpoint_dir / "filter_adapter_best.pt")
        logger.info("Task epoch %d: %s", epoch + 1, record)
        targets_converged = float(loss_total) <= 1.0e-12
        del images, result, loss_base, loss_curvature, loss_total, max_curvature
        torch.cuda.empty_cache()
        if targets_converged:
            logger.info(
                "All configured task targets were satisfied at epoch %d; "
                "stopping training normally.",
                epoch + 1,
            )
            break
        if filter_converged:
            logger.info(
                "Learnable filter converged at epoch %d after %d consecutive "
                "qualifying response-change checks; stopping filter-only training.",
                epoch + 1,
                convergence_checks,
            )
            break


def train(args: argparse.Namespace) -> None:
    _validate_args(args)
    _log_learnable_component_status(args)
    if args.dataset_manifest is not None:
        logger.info(
            "Loaded %d paired training case(s) from %s for dose(s) %s, "
            "slice thickness(es) %s, and kernel(s) %s; "
            "skipped %d row(s) without proj_path and %d without img_path",
            len(args.cases),
            args.dataset_manifest,
            ", ".join(args.dataset_doses),
            (
                "all"
                if args.dataset_slice_thicknesses is None
                else ", ".join(args.dataset_slice_thicknesses)
            ),
            (
                "all"
                if args.dataset_kernels is None
                else ", ".join(args.dataset_kernels)
            ),
            args.dataset_skipped_missing_projection,
            args.dataset_skipped_missing_image,
        )
        if args.dataset_validation_case_count:
            logger.info(
                "Loaded %d validation case(s) from the same manifest: %s",
                args.dataset_validation_case_count,
                ", ".join(args.dataset_validation_patient_ids),
            )
        for skipped_row in args.dataset_skipped_rows:
            logger.warning("Skipping manifest %s", skipped_row)
    if args.validation_cases and not args.evaluate_only:
        logger.info(
            "Validation every %d %s(s); early stopping %s; patience=%d validation checks",
            args.validation_interval, args.validation_unit,
            "enabled" if args.early_stop else "disabled", args.early_stop_patience,
        )
    if args.early_stop:
        if args.early_stop_unit == "step":
            logger.info(
                "Step-based early stopping: validate every %d z-chunk steps, "
                "minimum %d steps, patience %d validation checks, min_delta %.8g",
                args.validation_step_interval,
                args.early_stop_min_steps,
                args.early_stop_patience,
                args.early_stop_min_delta,
            )
        else:
            logger.info(
                "Epoch-based early stopping: validate every %d epoch(s), "
                "patience %d validation checks, min_delta %.8g",
                args.validation_interval,
                args.early_stop_patience,
                args.early_stop_min_delta,
            )
    if args.task_filter_training_enabled:
        _train_task_filter(args)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Adaptive-filter training requires a CUDA GPU")
    device, dtype = torch.device(f"cuda:{args.gpu_id}"), torch.float32
    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "ckpt"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    regularizer = None if args.evaluate_only else _prepare_roi_regularizer(args)
    window, source_checkpoint = _load_window(args, device)
    cf1 = _load_cf1(args, device, source_checkpoint).eval()
    cf345 = CF345MergedModule(
        filter_name=args.filter_name,
        cf5_col_chunk=args.cf5_col_chunk,
        dtype=dtype,
        learnable_hilbert_window=(
            window if _use_learnable_cf4(args) else None
        ),
    ).to(device).eval()
    backprojector = KatsevichBackprojectionGPU(
        backproject_lambda_chunk_size=args.backproject_lambda_chunk_size,
        lambda_range_method=args.lambda_range_method,
    ).to(device).eval()
    _configure_trainable_reconstruction_modules(
        [cf1, cf345, backprojector],
        window,
        cf1,
        args,
    )

    diagnostic_cases = (
        args.validation_cases
        if args.diagnostic_cases == "validation_cases"
        else args.cases
    )
    diagnostic_output = (
        output_dir / "validation"
        if args.diagnostic_cases == "validation_cases"
        else output_dir
    )
    if args.diagnostic_cases == "validation_cases" and not args.validation_cases:
        raise ValueError(
            "diagnostic_cases=validation_cases requires validation_cases"
        )
    training_data_cache: SupervisedDataCache | None = (
        {} if args.cache_training_data else None
    )
    validation_data_cache: SupervisedDataCache | None = (
        {} if args.cache_validation_data else None
    )
    if args.cache_training_data:
        logger.info(
            "Training RAM cache enabled for %d case(s); cases will be cached "
            "after their first load",
            len(args.cases),
        )
    if args.cache_validation_data:
        if args.validation_cases:
            logger.info(
                "Validation RAM cache enabled for %d case(s)",
                len(args.validation_cases),
            )
        else:
            logger.warning(
                "training.cache_validation_data is enabled, but no validation "
                "cases are configured"
            )
    if args.evaluate_only:
        metrics = _evaluate_filter(
            args,
            diagnostic_cases,
            window,
            cf1,
            cf345,
            backprojector,
            diagnostic_output,
            device,
            dtype,
            epoch=0,
            export_window=_use_learnable_cf4(args),
            data_cache=(
                validation_data_cache
                if args.diagnostic_cases == "validation_cases"
                else training_data_cache
            ),
        )
        logger.info("Evaluation metrics: %s", metrics)
        torch.save(
            _training_checkpoint(args, window, None, 0, [], cf1=cf1),
            checkpoint_dir / "filter_adapter_latest.pt",
        )
        return

    optimizer = _build_optimizer(window, args, cf1)
    trainable = [
        parameter
        for module in (window, cf1)
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    start_epoch, history = _restore_optimizer(source_checkpoint, optimizer, args)
    global_step = int(args.global_step)
    resume_case_index = int(args.resume_case_index)
    resume_z_start = int(args.resume_z_start)
    (output_dir / "resolved_config.json").write_text(
        json.dumps(vars(args), indent=2), encoding="utf-8"
    )
    if (
        isinstance(cf1, LearnableCF1Derivative)
        and start_epoch == 0
        and global_step == 0
    ):
        _export_cf1_kernel(cf1, output_dir, 0)
    best_checkpoint_path = checkpoint_dir / "filter_adapter_best.pt"
    if args.resume_from:
        (best_validation_loss, checks_without_improvement,
         best_validation_epoch, best_validation_step) = validation_state(history, args)
    else:
        best_validation_loss = math.inf
        checks_without_improvement = 0
        best_validation_epoch = None
        best_validation_step = None
    stopped_early = False
    stop_reason = "max_epochs"
    (
        convergence_history,
        convergence_checks,
        previous_epoch_response,
    ) = _initialize_filter_convergence(args, window, output_dir)
    eagle_loss = (
        Eagle_Loss(
            patch_size=args.eagle_patch_size,
            cutoff=args.eagle_cutoff,
            cpu=False,
        ).to(device).eval()
        if args.use_eagle
        else None
    )
    if (
        args.save_epoch_zero_diagnostics
        and start_epoch == 0
        and global_step == 0
    ):
        initial = _evaluate_filter(
            args,
            args.validation_cases or diagnostic_cases,
            window,
            cf1,
            cf345,
            backprojector,
            output_dir / "validation" if args.validation_cases else diagnostic_output,
            device,
            dtype,
            epoch=0,
            export_window=True,
            data_cache=(
                validation_data_cache
                if args.validation_cases
                else training_data_cache
            ),
        )
        if args.validation_cases:
            initial_record = {
                "epoch": 0,
                "global_step": 0,
                "split": "validation",
                **initial,
            }
            initial_improved = False
            if args.validation_cases:
                (
                    best_validation_loss,
                    checks_without_improvement,
                    initial_improved,
                ) = update_early_stopping(
                    initial["loss"],
                    best_validation_loss,
                    checks_without_improvement,
                    args.early_stop_min_delta,
                )
                if initial_improved:
                    best_validation_epoch = 0
                    best_validation_step = 0
                initial_record.update(
                    early_stop_improved=initial_improved,
                    early_stop_best_loss=best_validation_loss,
                    early_stop_checks_without_improvement=checks_without_improvement,
                    early_stop_patience=args.early_stop_patience,
                )
            step_scheduler(optimizer, initial_record)
            history.append(initial_record)
            save_learning_rate_history(history, output_dir)
            _save_validation_history(history, output_dir, args)
            _save_training_history(history, output_dir)
            if initial_improved:
                torch.save(
                    _training_checkpoint(
                        args, window, optimizer, 0, history, cf1=cf1
                    ),
                    best_checkpoint_path,
                )

    should_stop_for_validation = False
    for epoch in range(start_epoch, args.epochs):
        should_stop_for_validation = False
        cases = list(args.cases)
        if args.shuffle:
            random.Random(args.seed + epoch).shuffle(cases)
        case_start = resume_case_index if epoch == start_epoch else 0
        if case_start < 0 or case_start > len(cases):
            raise ValueError(
                f"Checkpoint resume_case_index {case_start} is invalid for "
                f"{len(cases)} training cases"
            )
        epoch_loss = 0.0
        processed_case_count = 0
        processed_step_count = 0
        window.train(args.train_filter)
        for case_index, case in enumerate(
            cases[case_start:], start=case_start + 1
        ):
            case_name = str(case["patient_id"]).strip()
            print(
                f"[epoch {epoch + 1}, {case_index}/{len(cases)}] "
                f"Reconstructing: {case_name}",
                flush=True,
            )
            projection, target_images, geometry = _load_supervised_case_data(
                args, case, training_data_cache
            )
            sinogram = torch.as_tensor(projection, device="cpu", dtype=dtype)
            target_volume = target_images
            total_slices = len(target_volume)
            range_start, range_stop = slice_bounds(case, total_slices)
            case_z_start = training_slice_start(
                range_start, range_stop, args.z_chunk_size,
                resume_z_start if epoch == start_epoch and case_index == case_start + 1 else 0,
            )
            if regularizer is not None:
                regularizer.validate_volume(case_name, target_volume.shape)
            save_diagnostics = (
                args.diagnostic_cases == "training_cases"
                and (epoch + 1) % args.diagnostic_interval == 0
                and case_z_start == range_start
            )
            predictions: list[np.ndarray] = []
            targets: list[np.ndarray] = []
            case_optimization_loss = 0.0
            case_step_count = 0

            for z_start in range(
                case_z_start, range_stop, args.z_chunk_size
            ):
                z_end = min(z_start + args.z_chunk_size, range_stop)
                optimizer.zero_grad(set_to_none=True)
                knots_before = (
                    window.raw_freq_knots.detach().clone()
                    if args.train_filter
                    else None
                )
                cf1_before = (
                    cf1.residual_kernel.detach().clone()
                    if args.train_cf1
                    and isinstance(cf1, LearnableCF1Derivative)
                    else None
                )
                if args.stream_filtering:
                    filtered, td_mask, filtered_provider = (
                        _prepare_stream_filtering(
                            sinogram,
                            geometry,
                            cf1,
                            cf345,
                            args.cf_batch_size,
                            device,
                            dtype,
                        )
                    )
                else:
                    filtered, td_mask = _filter_projections(
                        sinogram,
                        geometry,
                        cf1,
                        cf345,
                        args.cf_batch_size,
                        device,
                        dtype,
                    )
                    filtered_provider = None
                prediction = _backproject_z_chunk(
                    filtered,
                    geometry,
                    backprojector,
                    td_mask,
                    z_start,
                    z_end,
                    device,
                    dtype,
                    args.hu_calibration,
                    filtered_provider=filtered_provider,
                    **_case_calibration_kwargs(args, case),
                )
                target = torch.as_tensor(
                    target_volume[z_start:z_end], device=device, dtype=dtype
                )
                image_loss, terms = _image_losses(
                    prediction, target, args, eagle_loss
                )
                chunk_term_values = {
                    name: float(value.detach())
                    for name, value in terms.items()
                }
                step_loss = image_loss
                chunk_reg = chunk_shape = chunk_energy = 0.0
                chunk_roi_count = 0
                if regularizer is not None:
                    reg = regularizer(
                        prediction,
                        target,
                        [case_name] * (z_end - z_start),
                        range(z_start, z_end),
                    )
                    step_loss = step_loss + args.lambda_reg * reg["loss_reg"]
                    chunk_reg = float(reg["loss_reg"].detach())
                    chunk_shape = float(reg["loss_shape"].detach())
                    chunk_energy = float(reg["loss_energy"].detach())
                    chunk_roi_count = int(reg["valid_roi_count"])
                if save_diagnostics:
                    predictions.append(prediction.detach().cpu().numpy())
                    targets.append(target.detach().cpu().numpy())
                loss_curvature_train, _, _ = dense_window_curvature(
                    window, args.filter_loss_samples
                )
                curvature_train_value = float(loss_curvature_train.detach())
                if isinstance(cf1, LearnableCF1Derivative):
                    loss_cf1_regularization_train = cf1.regularization_loss(
                        geometry,
                        dc_weight=args.cf1_dc_weight,
                        residual_weight=args.cf1_residual_weight,
                    )
                else:
                    loss_cf1_regularization_train = torch.zeros(
                        (), device=device, dtype=dtype
                    )
                cf1_regularization_train_value = float(
                    loss_cf1_regularization_train.detach()
                )
                step_loss = (
                    step_loss
                    + args.lambda_curvature * loss_curvature_train
                    + args.lambda_cf1_regularization
                    * loss_cf1_regularization_train
                )
                step_total = float(step_loss.detach())
                backward_memory_before = _cuda_memory_stats(device)
                if backward_memory_before is not None:
                    torch.cuda.reset_peak_memory_stats(device)
                step_loss.backward()
                backward_memory_record = _log_backward_cuda_memory(
                    device=device,
                    case_name=case_name,
                    z_start=z_start,
                    z_end=z_end,
                    before=backward_memory_before,
                )
                gradient = window.raw_freq_knots.grad
                if args.train_filter and (
                    gradient is None
                    or not torch.isfinite(gradient).all()
                    or not torch.any(gradient.abs() > 0)
                ):
                    raise RuntimeError(
                        "No finite, non-zero gradient reached the adaptive filter"
                    )
                cf1_gradient = (
                    cf1.residual_kernel.grad
                    if isinstance(cf1, LearnableCF1Derivative)
                    else None
                )
                if args.train_cf1 and (
                    cf1_gradient is None
                    or not torch.isfinite(cf1_gradient).all()
                    or not torch.any(cf1_gradient.abs() > 0)
                ):
                    raise RuntimeError(
                        "No finite, non-zero gradient reached the learnable CF1 kernel"
                    )
                if args.gradient_clip is not None:
                    torch.nn.utils.clip_grad_norm_(trainable, args.gradient_clip)
                gradient_norm = (
                    float(gradient.detach().norm())
                    if gradient is not None
                    else 0.0
                )
                cf1_gradient_norm = (
                    float(cf1_gradient.detach().norm())
                    if cf1_gradient is not None
                    else 0.0
                )
                optimizer.step()
                if args.train_filter and not torch.any(
                    window.raw_freq_knots.detach() != knots_before
                ):
                    raise RuntimeError(
                        "Optimizer step did not change the adaptive filter"
                    )
                if (
                    args.train_cf1
                    and cf1_before is not None
                    and not torch.any(
                        cf1.residual_kernel.detach() != cf1_before
                    )
                ):
                    raise RuntimeError(
                        "Optimizer step did not change the CF1 kernel"
                    )

                with torch.no_grad():
                    gains = window.knot_gains()
                    loss_curvature, max_curvature, _ = dense_window_curvature(
                        window, args.filter_loss_samples
                    )
                    loss_cf1_regularization = (
                        cf1.regularization_loss(
                            geometry,
                            dc_weight=args.cf1_dc_weight,
                            residual_weight=args.cf1_residual_weight,
                        )
                        if isinstance(cf1, LearnableCF1Derivative)
                        else torch.zeros((), device=device, dtype=dtype)
                    )
                    window_min = float(gains.min())
                    window_max = float(gains.max())
                    window_mean = float(gains.mean())
                    window_std = float(gains.std(unbiased=False))
                    absolute_change = (gains - 1.0).abs()
                image_total = float(image_loss.detach())
                step_base = image_total + (
                    args.lambda_reg * chunk_reg
                    if regularizer is not None
                    else 0.0
                )
                weighted_curvature = (
                    args.lambda_curvature * curvature_train_value
                )
                weighted_cf1_regularization = (
                    args.lambda_cf1_regularization
                    * cf1_regularization_train_value
                )
                epoch_loss += step_total
                case_optimization_loss += step_total
                processed_step_count += 1
                case_step_count += 1
                global_step += 1
                save_step_output = (
                    args.step_output_interval is not None
                    and global_step % args.step_output_interval == 0
                )
                reconstruction_tiff = None
                target_tiff = None
                if save_step_output:
                    step_tiff_metadata = {
                        "case_name": case_name,
                        "global_step": global_step,
                        "z_start": z_start,
                        "z_end": z_end,
                    }
                    reconstruction_tiff = _save_step_reconstruction_tiff(
                        prediction,
                        output_dir,
                        **step_tiff_metadata,
                    )
                    target_tiff = _save_step_target_tiff(
                        target,
                        output_dir,
                        **step_tiff_metadata,
                    )
                record = {
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "case_name": case_name,
                    "z_start": z_start,
                    "z_end": z_end,
                    "loss": step_total,
                    "loss_total": step_total,
                    "loss_image": image_total,
                    "loss_base": step_base,
                    "loss_curvature": curvature_train_value,
                    "post_step_loss_curvature": float(loss_curvature),
                    "loss_weighted_curvature": weighted_curvature,
                    "lambda_curvature": float(args.lambda_curvature),
                    "max_abs_curvature": float(max_curvature),
                    "loss_cf1_regularization": (
                        cf1_regularization_train_value
                    ),
                    "post_step_loss_cf1_regularization": float(
                        loss_cf1_regularization
                    ),
                    "loss_weighted_cf1_regularization": (
                        weighted_cf1_regularization
                    ),
                    "lambda_cf1_regularization": float(
                        args.lambda_cf1_regularization
                    ),
                    "dense_frequency_response_file": (
                        "learned_hilbert_window/"
                        f"learned_hilbert_window_{epoch + 1}.csv"
                    ),
                    **{
                        f"loss_{name}": value
                        for name, value in chunk_term_values.items()
                    },
                    **{
                        f"loss_weighted_{name}": (
                            getattr(args, f"lambda_{name}") * value
                        )
                        for name, value in chunk_term_values.items()
                    },
                    "window_min": window_min,
                    "window_max": window_max,
                    "window_mean": window_mean,
                    "window_std": window_std,
                    "mean_abs_window_change": float(absolute_change.mean()),
                    "max_abs_window_change": float(absolute_change.max()),
                    "gradient_norm": gradient_norm,
                    "filter_gradient_norm": gradient_norm,
                    "cf1_gradient_norm": cf1_gradient_norm,
                    "cf1_residual_l2_norm": (
                        float(cf1.residual_kernel.detach().norm())
                        if isinstance(cf1, LearnableCF1Derivative)
                        else 0.0
                    ),
                    "reconstruction_tiff": (
                        reconstruction_tiff.relative_to(output_dir).as_posix()
                        if reconstruction_tiff is not None
                        else None
                    ),
                    "target_tiff": (
                        target_tiff.relative_to(output_dir).as_posix()
                        if target_tiff is not None
                        else None
                    ),
                    **backward_memory_record,
                }
                if regularizer is not None:
                    record.update(
                        loss_reg=chunk_reg,
                        loss_shape=chunk_shape,
                        loss_energy=chunk_energy,
                        loss_weighted_reg=args.lambda_reg * chunk_reg,
                        valid_roi_count=chunk_roi_count,
                    )
                history.append(record)
                del (
                    prediction,
                    target,
                    image_loss,
                    step_loss,
                    terms,
                    filtered,
                    td_mask,
                    filtered_provider,
                )
                torch.cuda.empty_cache()
                if _step_validation_due(args, global_step):
                    metrics = _evaluate_filter(
                        args,
                        args.validation_cases,
                        window,
                        cf1,
                        cf345,
                        backprojector,
                        output_dir / "validation",
                        device,
                        dtype,
                        epoch=epoch + 1,
                        export_window=False,
                        global_step=global_step,
                        data_cache=validation_data_cache,
                    )
                    (
                        best_validation_loss,
                        checks_without_improvement,
                        validation_improved,
                    ) = update_early_stopping(
                        metrics["loss"],
                        best_validation_loss,
                        checks_without_improvement,
                        args.early_stop_min_delta,
                    )
                    if validation_improved:
                        best_validation_epoch = epoch + 1
                        best_validation_step = global_step
                    validation_warmup = (
                        global_step < args.early_stop_min_steps
                    )
                    if validation_warmup:
                        # Warm-up checks may establish a better baseline, but
                        # they do not consume early-stopping patience.
                        checks_without_improvement = 0
                    should_stop_for_validation = (
                        args.early_stop and not validation_warmup
                        and checks_without_improvement
                        >= args.early_stop_patience
                    )
                    validation_record = {
                        "epoch": epoch + 1,
                        "global_step": global_step,
                        "split": "validation",
                        **metrics,
                        "early_stop_improved": validation_improved,
                        "early_stop_best_loss": best_validation_loss,
                        "early_stop_checks_without_improvement": (
                            checks_without_improvement
                        ),
                        "early_stop_patience": args.early_stop_patience,
                        "early_stop_unit": "step",
                        "early_stop_warmup": validation_warmup,
                    }
                    step_scheduler(optimizer, validation_record)
                    history.append(validation_record)
                    save_learning_rate_history(history, output_dir)
                    _save_validation_history(history, output_dir, args)
                    _save_training_history(history, output_dir)
                    resume_case = (
                        case_index if z_end == range_stop else case_index - 1
                    )
                    next_z_start = 0 if z_end == range_stop else z_end
                    validation_checkpoint = _training_checkpoint(
                        args,
                        window,
                        optimizer,
                        epoch,
                        history,
                        extra={
                            "checkpoint_kind": "step_validation",
                            "global_step": global_step,
                            "resume_epoch": epoch,
                            "resume_case_index": resume_case,
                            "resume_z_start": next_z_start,
                        },
                        cf1=cf1,
                    )
                    torch.save(
                        validation_checkpoint,
                        checkpoint_dir / "filter_adapter_latest.pt",
                    )
                    if validation_improved:
                        torch.save(validation_checkpoint, best_checkpoint_path)
                        logger.info(
                            "Saved validation-best filter checkpoint at step "
                            "%d (epoch %d): loss=%.8g",
                            global_step,
                            epoch + 1,
                            best_validation_loss,
                        )
                if save_step_output:
                    _save_step_artifacts(
                        args=args,
                        window=window,
                        cf1=cf1,
                        optimizer=optimizer,
                        output_dir=output_dir,
                        checkpoint_dir=checkpoint_dir,
                        epoch_index=epoch,
                        case_index=(
                            case_index if z_end == range_stop
                            else case_index - 1
                        ),
                        resume_z_start=(
                            0 if z_end == range_stop else z_end
                        ),
                        global_step=global_step,
                        history=history,
                    )
                print(
                    f"Completed step {global_step}: {case_name} z "
                    f"[{z_start}:{z_end}]/{total_slices}, "
                    f"loss={step_total:.6f}",
                    flush=True,
                )
                if should_stop_for_validation:
                    break

            case_completed = z_end == range_stop
            if case_completed:
                processed_case_count += 1
            resume_z_start = 0
            if save_diagnostics and case_completed:
                save_filter_case_diagnostics(
                    Path(args.output_dir) / case_name,
                    epoch + 1,
                    np.concatenate(predictions),
                    np.concatenate(targets),
                )
                if "slice_range" in case:
                    mapping_path = Path(args.output_dir) / case_name / f"epoch_{epoch + 1:03d}" / "global_slice_indices.json"
                    mapping_path.write_text(json.dumps(list(range(range_start, range_stop))), encoding="utf-8")
            status = "Completed" if case_completed else "Stopped during"
            print(
                f"{status} {case_name}: {case_step_count} z-chunk step(s), "
                f"average loss={case_optimization_loss / max(case_step_count, 1):.6f}",
                flush=True,
            )
            del target_volume, sinogram
            torch.cuda.empty_cache()
            if should_stop_for_validation:
                break

        if should_stop_for_validation:
            stopped_early = True
            stop_reason = "validation_loss"
            logger.info(
                "Filter early stopping at step %d (epoch %d) after %d "
                "validation checks without an improvement greater than %.8g; "
                "best step=%s, best loss=%.8g",
                global_step,
                epoch + 1,
                checks_without_improvement,
                args.early_stop_min_delta,
                best_validation_step,
                best_validation_loss,
            )
            break

        resume_case_index = 0
        resume_z_start = 0

        (
            filter_converged,
            convergence_checks,
            previous_epoch_response,
        ) = _update_filter_convergence(
            args,
            window,
            output_dir,
            epoch + 1,
            convergence_history,
            convergence_checks,
            previous_epoch_response,
        )
        _export_window(
            window, output_dir, epoch + 1, args.plot_window,
            dense_samples=args.filter_loss_samples,
            lambda_curvature=args.lambda_curvature,
        )
        if isinstance(cf1, LearnableCF1Derivative):
            _export_cf1_kernel(cf1, output_dir, epoch + 1)
        _save_training_history(history, output_dir)
        _plot_loss_history(
            history,
            output_dir,
            use_mse=args.use_mse,
            use_l1=args.use_l1,
            use_ssim=args.use_ssim,
            use_eagle=args.use_eagle,
            use_reg_loss=args.use_reg_loss,
        )
        if regularizer is not None:
            training_history = [
                record
                for record in history
                if record.get("split", "training") == "training"
            ]
            epochs = sorted({record["epoch"] for record in training_history})
            summaries = [
                {
                    "epoch": value,
                    **summarize_roi_history(
                        [record for record in training_history if record["epoch"] == value]
                    ),
                }
                for value in epochs
            ]
            (output_dir / "training_roi_history.json").write_text(
                json.dumps(summaries, indent=2), encoding="utf-8"
            )
        validation_improved = False
        should_stop_for_validation = False
        if end_epoch_validation_due(
            args, epoch + 1, global_step, history,
            final=(epoch + 1 == args.epochs or filter_converged),
        ):
            metrics = _evaluate_filter(
                args,
                args.validation_cases,
                window,
                cf1,
                cf345,
                backprojector,
                output_dir / "validation",
                device,
                dtype,
                epoch=epoch + 1,
                export_window=False,
                data_cache=validation_data_cache,
            )
            validation_record = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "split": "validation",
                **metrics,
            }
            if args.validation_cases:
                (
                    best_validation_loss,
                    checks_without_improvement,
                    validation_improved,
                ) = update_early_stopping(
                    metrics["loss"],
                    best_validation_loss,
                    checks_without_improvement,
                    args.early_stop_min_delta,
                )
                if validation_improved:
                    best_validation_epoch = epoch + 1
                    best_validation_step = global_step
                validation_warmup = global_step < args.early_stop_min_steps
                if validation_warmup:
                    checks_without_improvement = 0
                should_stop_for_validation = (
                    args.early_stop and not validation_warmup
                    and checks_without_improvement >= args.early_stop_patience
                )
                validation_record.update(
                    early_stop_improved=validation_improved,
                    early_stop_best_loss=best_validation_loss,
                    early_stop_checks_without_improvement=checks_without_improvement,
                    early_stop_patience=args.early_stop_patience,
                    early_stop_unit=args.validation_unit,
                    early_stop_warmup=validation_warmup,
                )
            step_scheduler(optimizer, validation_record)
            history.append(validation_record)
            save_learning_rate_history(history, output_dir)
            _save_validation_history(history, output_dir, args)
            _save_training_history(history, output_dir)
        checkpoint = _training_checkpoint(
            args,
            window,
            optimizer,
            epoch + 1,
            history,
            extra={"global_step": global_step},
            cf1=cf1,
        )
        torch.save(checkpoint, checkpoint_dir / "filter_adapter_latest.pt")
        if validation_improved:
            torch.save(checkpoint, best_checkpoint_path)
            logger.info(
                "Saved validation-best filter checkpoint at epoch %d: loss=%.8g",
                epoch + 1,
                best_validation_loss,
            )
        print(
            f"Epoch {epoch + 1}/{args.epochs} completed | "
            f"average z-chunk loss="
            f"{epoch_loss / max(processed_step_count, 1):.6f} | "
            f"cases={processed_case_count}, steps={processed_step_count}",
            flush=True,
        )
        if should_stop_for_validation:
            stopped_early = True
            stop_reason = "validation_loss"
            logger.info(
                "Filter early stopping at epoch %d after %d validation checks "
                "without an improvement greater than %.8g; best epoch=%s, "
                "best loss=%.8g",
                epoch + 1,
                checks_without_improvement,
                args.early_stop_min_delta,
                best_validation_epoch,
                best_validation_loss,
            )
            break
        if filter_converged:
            stopped_early = True
            stop_reason = "filter_convergence"
            logger.info(
                "Learnable filter converged at epoch %d after %d consecutive "
                "qualifying response-change checks; stopping filter-only training.",
                epoch + 1,
                convergence_checks,
            )
            break

    if args.early_stop:
        summary = {
            "enabled": True,
            "stopped_early": stopped_early,
            "stop_reason": stop_reason,
            "patience": args.early_stop_patience,
            "min_delta": args.early_stop_min_delta,
            "unit": args.early_stop_unit,
            "validation_step_interval": args.validation_step_interval,
            "min_steps": args.early_stop_min_steps,
            "best_epoch": best_validation_epoch,
            "best_step": best_validation_step,
            "best_validation_loss": (
                best_validation_loss
                if math.isfinite(best_validation_loss)
                else None
            ),
            "checks_without_improvement": checks_without_improvement,
            "best_checkpoint": str(best_checkpoint_path),
            "latest_checkpoint": str(
                checkpoint_dir / "filter_adapter_latest.pt"
            ),
        }
        (output_dir / "filter_early_stopping.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train the adaptive Katsevich filter with optional learnable CF1, "
            "without an image-domain denoiser"
        )
    )
    parser.add_argument("--config", required=True)
    return parser


def _load_yaml_args(path: str | Path) -> argparse.Namespace:
    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict):
        raise TypeError("The YAML root must be a mapping")
    allowed_sections = {
        "reconstruction",
        "adaptive_filter",
        "learnable_cf1",
        "training",
        "loss",
        "dataset",
        "cases",
        "validation_cases",
        "task_filter_training",
        "targets",
        "data",
        "roi",
    }
    unknown_sections = set(config) - allowed_sections
    if unknown_sections:
        raise ValueError(
            "Unknown filter-only YAML section(s): "
            + ", ".join(sorted(unknown_sections))
        )

    defaults = dict(FILTER_TRAINING_DEFAULTS)
    defaults.update(
        task_filter_training_enabled=False,
        task_mode="contrast",
        task_primary_weight=1.0,
        task_constraint_weight=10.0,
        task_hu_anchor_weight=0.0,
        task_hu_anchor_scale=100.0,
        task_eps=1.0e-6,
        task_save_roi_previews=True,
        task_roi_preview_hu_min=None,
        task_roi_preview_hu_max=None,
        early_stop=False,
        early_stop_unit="epoch",
        validation_unit=None,
        validation_interval=None,
        lr_scheduler_enabled=False,
        lr_scheduler_patience=5,
        early_stop_patience=10,
        early_stop_min_delta=0.0,
        early_stop_min_steps=0,
        validation_step_interval=500,
        cache_training_data=False,
        cache_validation_data=False,
        filter_convergence_enabled=False,
        filter_convergence_relative_l2_threshold=1.0e-4,
        filter_convergence_max_abs_threshold=1.0e-3,
        filter_convergence_patience=5,
        filter_convergence_min_epochs=5,
        log_level="INFO",
        file_log_level="DEBUG",
        log_file=None,
        step_output_interval=None,
        use_circular_fov_loss=False,
        circular_fov_diameter=512.0,
        train_cf1=False,
        cf1_absolute_residual=False,
        cf1_kernel_size_lambda=3,
        cf1_kernel_size_w=1,
        cf1_kernel_size_alpha=3,
        cf1_residual_init_std=0.0,
        cf1_lr=None,
        cf1_weight_decay=0.0,
        lambda_cf1_regularization=0.0,
        cf1_dc_weight=1.0,
        cf1_residual_weight=1.0,
        dataset_manifest=None,
        dataset_data_root=None,
        dataset_doses=None,
        dataset_slice_thicknesses=None,
        dataset_kernels=None,
        dataset_patient_ids=None,
        dataset_validation_patient_ids=[],
        dataset_validation_case_count=0,
        dataset_selected_rows=0,
        dataset_skipped_missing_projection=0,
        dataset_skipped_missing_image=0,
        dataset_skipped_rows=[],
    )
    cf1_section = config.get("learnable_cf1", {})
    if not isinstance(cf1_section, dict):
        raise TypeError("learnable_cf1 must be a mapping")
    cf1_option_names = {
        "enabled": "train_cf1",
        "absolute_residual": "cf1_absolute_residual",
        "kernel_size_lambda": "cf1_kernel_size_lambda",
        "kernel_size_w": "cf1_kernel_size_w",
        "kernel_size_alpha": "cf1_kernel_size_alpha",
        "residual_init_std": "cf1_residual_init_std",
        "lr": "cf1_lr",
        "weight_decay": "cf1_weight_decay",
        "regularization_weight": "lambda_cf1_regularization",
        "dc_weight": "cf1_dc_weight",
        "residual_weight": "cf1_residual_weight",
    }
    unknown_cf1 = set(cf1_section) - set(cf1_option_names)
    if unknown_cf1:
        raise ValueError(
            "Unknown learnable_cf1 option(s): "
            + ", ".join(sorted(unknown_cf1))
        )
    for key, value in cf1_section.items():
        defaults[cf1_option_names[key]] = value
    task_section = config.get("task_filter_training", {})
    if not isinstance(task_section, dict):
        raise TypeError("task_filter_training must be a mapping")
    task_option_names = {
        "enabled": "task_filter_training_enabled",
        "mode": "task_mode",
        "primary_weight": "task_primary_weight",
        "constraint_weight": "task_constraint_weight",
        "hu_anchor_weight": "task_hu_anchor_weight",
        "hu_anchor_scale": "task_hu_anchor_scale",
        "eps": "task_eps",
        "save_roi_previews": "task_save_roi_previews",
        "roi_preview_hu_min": "task_roi_preview_hu_min",
        "roi_preview_hu_max": "task_roi_preview_hu_max",
    }
    unknown_task = set(task_section) - set(task_option_names)
    if unknown_task:
        raise ValueError(
            "Unknown task_filter_training option(s): "
            + ", ".join(sorted(unknown_task))
        )
    for key, value in task_section.items():
        defaults[task_option_names[key]] = value
    task_enabled = defaults["task_filter_training_enabled"]
    if not isinstance(task_enabled, bool):
        raise ValueError("task_filter_training.enabled must be true or false")
    values: dict[str, Any] = {}
    for section_name in ("reconstruction", "adaptive_filter", "training", "loss"):
        section = config.get(section_name, {})
        if not isinstance(section, dict):
            raise TypeError(f"YAML '{section_name}' must be a mapping")
        for key, value in section.items():
            name = str(key).replace("-", "_")
            if section_name == "adaptive_filter" and name == "enabled":
                name = "train_filter"
            if section_name == "training" and name == "weight_decay":
                logger.warning(
                    "training.weight_decay is deprecated for CF4; "
                    "move it to adaptive_filter.weight_decay"
                )
            if section_name == "training" and name == "lr":
                logger.warning(
                    "training.lr is deprecated for filter-only training; "
                    "move it to adaptive_filter.lr"
                )
            if section_name == "training" and name == "train_filter":
                logger.warning(
                    "training.train_filter is deprecated for filter-only "
                    "training; use adaptive_filter.enabled"
                )
            if task_enabled and section_name == "loss" and name in {
                "primary_weight",
                "constraint_weight",
                "hu_anchor_weight",
                "hu_anchor_scale",
            }:
                defaults[f"task_{name}"] = value
                continue
            if isinstance(value, dict) and name not in {"reg_loss", "geometry_config"}:
                raise ValueError(
                    f"Nested training option {section_name}.{name} is unsupported"
                )
            if name in values:
                raise ValueError(f"Duplicate YAML option across sections: {name}")
            values[name] = value
    unknown = set(values) - set(defaults)
    if unknown:
        raise ValueError(
            f"Unknown filter-training option(s): {', '.join(sorted(unknown))}"
        )
    defaults.update(values)
    if defaults["use_reg_loss"]:
        for key in (
            "augmentation",
            "augmentations",
            "transforms",
            "random_crop",
            "resize",
            "flip",
        ):
            if config.get(key):
                raise ValueError(f"ROI coordinate mapping for '{key}' is unsupported")
    if task_enabled:
        if "dataset" in config:
            raise ValueError(
                "dataset manifests are supported by supervised training, not "
                "task_filter_training"
            )
        raw_data = config.get("data")
        if not isinstance(raw_data, list) or len(raw_data) != 1:
            raise ValueError("Reference-free task training requires exactly one data case")
        raw_case = raw_data[0]
        if not isinstance(raw_case, dict):
            raise ValueError("data[0] must be a mapping")
        case = {str(key).replace("-", "_"): value for key, value in raw_case.items()}
        missing = {"patient_id", "proj"} - set(case)
        if missing:
            raise ValueError(f"data[0] is missing: {', '.join(sorted(missing))}")
        geometry_img = case.get("geometry_img", case.get("target_img"))
        geometry_options = case.get("geometry")
        if not geometry_img and (
            not isinstance(geometry_options, dict) or not geometry_options
        ):
            raise ValueError(
                "data[0] requires geometry_img or a manual geometry mapping"
            )
        if geometry_options is not None and not isinstance(geometry_options, dict):
            raise ValueError("data[0].geometry must be a mapping")
        if "reverse_projection_order" in case and not isinstance(
            case["reverse_projection_order"], bool
        ):
            raise ValueError("data[0].reverse_projection_order must be true or false")
        if geometry_img:
            case["geometry_img"] = geometry_img
        case.pop("target_img", None)
        task_roi = config.get("roi")
        task_targets = config.get("targets", {})
        if not isinstance(task_targets, dict):
            raise ValueError("targets must be a mapping")
        cases, validation_cases = [], []
    else:
        dataset_config = config.get("dataset")
        if dataset_config is not None:
            if config.get("cases"):
                raise ValueError(
                    "Configure either YAML 'dataset' or explicit 'cases', not both"
                )
            (
                manifest_cases,
                manifest_validation_cases,
                manifest_metadata,
            ) = _load_manifest_training_cases(dataset_config)
            if manifest_validation_cases and config.get("validation_cases"):
                raise ValueError(
                    "Configure either dataset.validation_patient_ids or "
                    "explicit validation_cases, not both"
                )
            normalized_config = dict(config)
            normalized_config["cases"] = manifest_cases
            if manifest_validation_cases:
                normalized_config["validation_cases"] = (
                    manifest_validation_cases
                )
            cases, validation_cases = normalize_training_cases(
                normalized_config
            )
            defaults.update(manifest_metadata)
        else:
            cases, validation_cases = normalize_training_cases(config)
        case, task_roi, task_targets = None, [], {}
    return argparse.Namespace(
        config=str(path),
        cases=cases,
        validation_cases=validation_cases,
        task_data=[] if case is None else [case],
        task_roi=task_roi,
        task_targets=task_targets,
        **defaults,
    )


def _validate_args(args: argparse.Namespace) -> None:
    validate_filter_training_args(
        args, require_image_loss=not args.task_filter_training_enabled
    )
    for name in ("log_level", "file_log_level"):
        value = str(getattr(args, name)).upper()
        if value not in LOG_LEVEL_NAMES:
            raise ValueError(
                f"training.{name} must be one of: "
                + ", ".join(sorted(LOG_LEVEL_NAMES))
            )
        setattr(args, name, value)
    if args.log_file is not None and not isinstance(args.log_file, (str, Path)):
        raise ValueError("training.log_file must be a path string or null")
    for name in ("cache_training_data", "cache_validation_data"):
        if not isinstance(getattr(args, name), bool):
            raise ValueError(f"training.{name} must be true or false")
    if args.step_output_interval is not None and (
        isinstance(args.step_output_interval, bool)
        or not isinstance(args.step_output_interval, int)
        or args.step_output_interval <= 0
    ):
        raise ValueError(
            "training.step_output_interval must be a positive integer or null"
        )
    if args.task_filter_training_enabled and args.step_output_interval is not None:
        raise ValueError(
            "training.step_output_interval is currently supported by supervised "
            "filter/CF1 training"
        )
    if not isinstance(args.use_circular_fov_loss, bool):
        raise ValueError("loss.use_circular_fov_loss must be true or false")
    if (
        isinstance(args.circular_fov_diameter, bool)
        or not math.isfinite(float(args.circular_fov_diameter))
        or float(args.circular_fov_diameter) <= 0
    ):
        raise ValueError(
            "loss.circular_fov_diameter must be finite and positive"
        )
    args.circular_fov_diameter = float(args.circular_fov_diameter)
    if not isinstance(args.train_cf1, bool):
        raise ValueError("learnable_cf1.enabled must be true or false")
    if not isinstance(args.cf1_absolute_residual, bool):
        raise ValueError(
            "learnable_cf1.absolute_residual must be true or false"
        )
    if (
        not args.cf1_absolute_residual
        and float(args.cf1_residual_init_std) != 0.0
    ):
        raise ValueError(
            "The dimensionless CF1 mode requires "
            "learnable_cf1.residual_init_std: 0.0"
        )
    for name in ("cf1_kernel_size_lambda", "cf1_kernel_size_alpha"):
        value = getattr(args, name)
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 3
            or value % 2 == 0
        ):
            raise ValueError(
                f"learnable_cf1.{name.removeprefix('cf1_')} must be an odd "
                "integer of at least 3"
            )
    if (
        isinstance(args.cf1_kernel_size_w, bool)
        or not isinstance(args.cf1_kernel_size_w, int)
        or args.cf1_kernel_size_w < 1
        or args.cf1_kernel_size_w % 2 == 0
    ):
        raise ValueError(
            "learnable_cf1.kernel_size_w must be a positive odd integer"
        )
    if args.cf1_lr is not None and (
        not math.isfinite(float(args.cf1_lr)) or float(args.cf1_lr) <= 0
    ):
        raise ValueError("learnable_cf1.lr must be finite and positive")
    for name in (
        "cf1_residual_init_std",
        "cf1_weight_decay",
        "lambda_cf1_regularization",
        "cf1_dc_weight",
        "cf1_residual_weight",
    ):
        value = float(getattr(args, name))
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"learnable_cf1.{name.removeprefix('cf1_')} must be finite "
                "and nonnegative"
            )
    if args.task_filter_training_enabled and args.train_cf1:
        raise ValueError(
            "learnable_cf1 is currently supported by supervised filter "
            "training, not reference-free task_filter_training"
        )
    if not isinstance(args.reverse_projection_order, bool):
        raise ValueError("reverse_projection_order must be true or false")
    calibration_cases = (
        args.task_data
        if args.task_filter_training_enabled
        else [*args.cases, *args.validation_cases]
    )
    validate_hu_calibration_cases(
        hu_calibration=args.hu_calibration,
        manual_calibration=args.manual_calibration,
        cases=calibration_cases,
        require_calibration=False,
        context="filter-only training",
    )
    if not isinstance(args.early_stop, bool):
        raise ValueError("training.early_stop must be true or false")
    normalize_schedule(args)
    scheduler_patience(args)
    if not isinstance(args.lr_scheduler_enabled, bool):
        raise ValueError("training.lr_scheduler_enabled must be true or false")
    if args.lr_scheduler_enabled and not args.evaluate_only and (args.task_filter_training_enabled or not args.validation_cases):
        raise ValueError("ReduceLROnPlateau requires supervised training with validation_cases")
    args.early_stop_unit = str(args.early_stop_unit).strip().casefold()
    if args.early_stop_unit not in {"epoch", "step"}:
        raise ValueError("training.early_stop_unit must be 'epoch' or 'step'")
    if (
        isinstance(args.early_stop_patience, bool)
        or not isinstance(args.early_stop_patience, int)
        or args.early_stop_patience <= 0
    ):
        raise ValueError("training.early_stop_patience must be a positive integer")
    if (
        not math.isfinite(float(args.early_stop_min_delta))
        or float(args.early_stop_min_delta) < 0
    ):
        raise ValueError(
            "training.early_stop_min_delta must be finite and nonnegative"
        )
    if (
        isinstance(args.early_stop_min_steps, bool)
        or not isinstance(args.early_stop_min_steps, int)
        or args.early_stop_min_steps < 0
    ):
        raise ValueError(
            "training.early_stop_min_steps must be a nonnegative integer"
        )
    if (
        isinstance(args.validation_step_interval, bool)
        or not isinstance(args.validation_step_interval, int)
        or args.validation_step_interval <= 0
    ):
        raise ValueError(
            "training.validation_step_interval must be a positive integer"
        )
    if args.early_stop and (
        args.task_filter_training_enabled
        or not args.validation_cases
    ):
        raise ValueError(
            "Filter early stopping requires supervised training, "
            "and at least one validation case"
        )
    if not isinstance(args.filter_convergence_enabled, bool):
        raise ValueError(
            "training.filter_convergence_enabled must be true or false"
        )
    for name in (
        "filter_convergence_relative_l2_threshold",
        "filter_convergence_max_abs_threshold",
    ):
        value = float(getattr(args, name))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"training.{name} must be finite and positive")
    for name in ("filter_convergence_patience", "filter_convergence_min_epochs"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"training.{name} must be a positive integer")
    if args.filter_convergence_enabled and not args.train_filter:
        raise ValueError(
            "Filter convergence monitoring requires adaptive_filter.enabled=true"
        )
    if args.filter_convergence_enabled and args.train_cf1:
        raise ValueError(
            "Filter convergence monitoring currently tracks only the Hilbert "
            "window; disable it while learnable_cf1.enabled=true"
        )
    if not args.evaluate_only and not (args.train_filter or args.train_cf1):
        raise ValueError(
            "Training requires adaptive_filter.enabled=true and/or "
            "learnable_cf1.enabled=true"
        )
    if args.task_filter_training_enabled:
        _build_task_loss(args)
        if not args.evaluate_only and args.filter_name.lower() != "none":
            raise ValueError("Reference-free task training must start from filter_name: none")
        if args.preserve_low_frequency_knots < 1:
            raise ValueError(
                "Reference-free task training requires preserve_low_frequency_knots >= 1"
            )
        if not args.evaluate_only and args.max_gain_change == 0:
            raise ValueError("Training requires max_gain_change greater than zero")
        if not args.evaluate_only and args.adaptation_strength != 1.0:
            raise ValueError("Training requires adaptation_strength: 1.0")
        if args.initialize_from and not args.evaluate_only:
            raise ValueError(
                "Reference-free task experiments must start from identity or resume_from"
            )
        if args.use_reg_loss:
            raise ValueError("Reference-free task training does not use reference-based reg_loss")
        if not isinstance(args.task_save_roi_previews, bool):
            raise ValueError("task_filter_training.save_roi_previews must be true or false")
        preview_limits = (
            args.task_roi_preview_hu_min,
            args.task_roi_preview_hu_max,
        )
        if (preview_limits[0] is None) != (preview_limits[1] is None):
            raise ValueError(
                "Set both roi_preview_hu_min and roi_preview_hu_max, or neither"
            )
        if (
            preview_limits[0] is not None
            and float(preview_limits[1]) <= float(preview_limits[0])
        ):
            raise ValueError("roi_preview_hu_max must be greater than roi_preview_hu_min")


def main() -> None:
    cli = build_parser().parse_args()
    args = _load_yaml_args(cli.config)
    _validate_args(args)
    _configure_training_logging(args)
    train(args)


if __name__ == "__main__":
    main()
