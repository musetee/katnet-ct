"""Run one or more CT reconstruction cases from a YAML configuration."""

from __future__ import annotations

import argparse
import csv
import copy
import json
import gc
import logging
import os
import time
import traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from KatNet.io import hu_calibration_settings, load_reconstruction_scan
from KatNet.logging_utils import add_logging_arguments, configure_logging_from_args
from KatNet.dataset.manifest import ScanManifestDataset
from KatNet.train.slice_selection import validate_slice_range, slice_bounds

logger = logging.getLogger(__spec__.name if __spec__ is not None else __name__)
METHODS = {"katsevich", "fdk", "rebin", "wfbp"}
DEFAULT_METHODS = ("fdk", "katsevich", "rebin")  # used when a config lists no methods
METHOD_ORDER = ("katsevich", "rebin", "fdk", "wfbp")
METHOD_FOLDER_PREFIX = {
    "katsevich": "kat",
    "fdk": "fdk",
    "rebin": "rebin",
    "wfbp": "wfbp",
}
STATE_FIELDS = (
    "patient_id",
    "dose",
    "slice_thickness",
    "status",
    "output_path",
    "started_at",
    "finished_at",
    "error",
)
BATCH_DEFAULTS: dict[str, Any] = {
    "progress_file": None,
    "state_file": None,
    "force_reconstruct": False,
    "continue_on_error": True,
}

# Former recon_all.py command-line defaults. YAML values override these.
RECON_DEFAULTS: dict[str, Any] = {
    "slice_range": None,
    "img_folder": None, "read_img_number": None,
    "projection_downsample_factor": 1,
    "output_dir": "outputs/katsevich_recon_trial", "dicom_subfolder": "dicom",
    "report_subfolder": None,
    "device": "cuda", "filter_name": "none", "no_hu_calibration": False,
    "manual_calibration": False, "a": None, "b": None,
    "save_dicom": False, "save_rebin_map": False,
    "if_reverse_projection_order": False, "dicom_window": None,
    "reverse_projection_order": False, "sinogram_order": "angles_u_z",
    "hu_factor": None, "image_shape": None,
    "image_position_first": None, "image_position_last": None,
    "pixel_spacing": (0.5, 0.5), "z_pixel_spacing": 1.0,
    "table_height": 0.0, "reconstruction_target_center": (0.0, 0.0, 0.0),
    "filter_scale": 1.0, "recon_scale": 1.0,
    "rebinned_sinogram": None, "verbose_rebin": False,
    "save_rebinned_tiff": False, "save_filtered_tiff": False,
    "cosine_preweight": True, "backprojection_weight": "distance_squared",
    "rebin_filter_z_chunk_size": 16, "rebin_z_batch_size": 32,
    "rebin_angle_batch_size": 32, "fdk_filter_view_chunk_size": 64,
    "fdk_backproject_view_chunk_size": 8, "cf5_col_chunk": 128,
    "wfbp_q": 0.6, "wfbp_z_chunk_size": 16, "wfbp_theta_chunk_size": 64,
    "cf_batch_size": 256, "backproject_lambda_chunk_size": 128, "z_chunk_size": 4, 
    "lambda_range_method": "pi_line", "stream_filtering": False,
    "accelerated": False,
    "ffs": "nominal",
}
CASE_METADATA_KEYS = {"patient_id", "dose", "slice_thickness", "kernel"}
ALLOWED_KEYS = (
    set(RECON_DEFAULTS)
    | CASE_METADATA_KEYS
    | {"case_name", "methods", "proj_folder"}
)


def prepare_case(case: Mapping[str, Any], defaults: Mapping[str, Any]) -> tuple[str, set[str], SimpleNamespace]:
    supplied = {**defaults, **case}
    unknown = set(supplied) - ALLOWED_KEYS
    if unknown:
        raise ValueError(f"Unknown reconstruction setting(s): {', '.join(sorted(unknown))}")
    methods_value = supplied.pop("methods", list(DEFAULT_METHODS))
    if not isinstance(methods_value, Sequence) or isinstance(methods_value, (str, bytes)):
        raise ValueError("methods must be a YAML list containing katsevich, fdk, and/or rebin")
    methods = set(methods_value)
    unknown_methods = methods - METHODS
    if unknown_methods:
        raise ValueError(f"Unknown reconstruction method(s): {', '.join(sorted(unknown_methods))}")
    if not methods:
        raise ValueError("At least one reconstruction method must be enabled")

    case_name = str(supplied.pop("case_name", None) or supplied.get("dicom_subfolder", "dicom"))
    values = {**RECON_DEFAULTS, **supplied}
    values["case_name"] = case_name
    args = SimpleNamespace(**values)
    if args.slice_range is not None:
        validate_slice_range({"slice_range": args.slice_range})
    if not isinstance(args.stream_filtering, bool):
        raise ValueError("stream_filtering must be true or false")
    if not isinstance(args.accelerated, bool):
        raise ValueError("accelerated must be true or false")
    calibration_info = hu_calibration_settings(args)
    if calibration_info["method"] == "manual-linear":
        args.a = calibration_info["a"]
        args.b = calibration_info["b"]
    elif calibration_info["method"] == "none":
        logger.warning(
            "Case %s has automatic and manual HU calibration disabled; output values "
            "will remain in the raw reconstruction scale",
            case_name,
        )
    return case_name, methods, args


def _manifest_case_subfolder(
    patient_id: str, dose: str, slice_thickness: str
) -> str:
    """Return a reconstruction subfolder compatible with manifest discovery."""
    thickness = str(slice_thickness).strip().casefold().replace(" ", "")
    if thickness in {"1mm", "3mm"}:
        dose_folder = (
            f"full_{thickness}" if dose == "fd" else f"quarter_{thickness}"
        )
    else:
        dose_folder = dose
    return str(Path(patient_id) / dose_folder)


def _manifest_cases(dataset_config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Resolve portable-manifest rows into reconstruction batch cases."""
    allowed = {
        "manifest", "data_root", "patient_ids", "doses", "kernel",
        "slice_thicknesses",
    }
    unknown = set(dataset_config) - allowed
    if unknown:
        raise ValueError(
            "Unknown reconstruction dataset setting(s): "
            + ", ".join(sorted(map(str, unknown)))
        )
    manifest = dataset_config.get("manifest")
    if not manifest or not str(manifest).strip():
        raise ValueError("YAML 'dataset.manifest' is required")
    data_root = dataset_config.get("data_root")
    if data_root is not None and not str(data_root).strip():
        data_root = None

    patient_values = dataset_config.get("patient_ids")
    if patient_values is None:
        selected_patients = None
    else:
        if (
            not isinstance(patient_values, list)
            or not patient_values
            or not all(str(value).strip() for value in patient_values)
        ):
            raise ValueError(
                "dataset.patient_ids must be null or a non-empty YAML list"
            )
        selected_patients = {
            str(value).strip().casefold() for value in patient_values
        }

    dose_values = dataset_config.get("doses", ["fd", "ld"])
    if not isinstance(dose_values, list) or not dose_values:
        raise ValueError("dataset.doses must be a non-empty YAML list")
    selected_doses = {str(value).strip().casefold() for value in dose_values}
    if selected_doses - {"fd", "ld"}:
        raise ValueError("dataset.doses may contain only fd and/or ld")

    thickness_values = dataset_config.get("slice_thicknesses")
    selected_thicknesses = None
    if thickness_values is not None:
        if not isinstance(thickness_values, list) or not thickness_values:
            raise ValueError(
                "dataset.slice_thicknesses must be null or a non-empty YAML list"
            )
        selected_thicknesses = {
            str(value).strip().casefold().replace(" ", "")
            for value in thickness_values
        }

    kernel_value = dataset_config.get("kernel", "B30")
    selected_kernel = None
    if kernel_value is not None:
        selected_kernel = str(kernel_value).strip().upper()
        if not selected_kernel:
            raise ValueError("dataset.kernel must be a non-empty string or null")

    dataset = ScanManifestDataset(manifest, data_root=data_root)
    rows = [dataset[index] for index in range(len(dataset))]
    for row in rows:
        row["_patient"] = str(
            row.get("patient_id", row.get("patient", ""))
        ).strip()
        row["_dose"] = str(row.get("dose", "")).strip().casefold()
        row["_thickness"] = str(
            row.get("slice_thickness", "") or ""
        ).strip().casefold().replace(" ", "")
        row["_kernel"] = str(row.get("kernel", "") or "").strip().upper()

    has_named_kernels = any(row["_kernel"] for row in rows)
    selected_rows = [
        row for row in rows
        if (
            selected_kernel is None
            or not has_named_kernels
            or row["_kernel"] == selected_kernel
        )
        and (
            selected_patients is None
            or row["_patient"].casefold() in selected_patients
        )
        and row["_dose"] in selected_doses
        and (
            selected_thicknesses is None
            or row["_thickness"] in selected_thicknesses
        )
    ]

    # A combined reconstruction manifest may repeat acquisition rows once per
    # recon_method. Reconstruction input identity does not include that field.
    unique_rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for row in selected_rows:
        key = (
            row["_patient"].casefold(), row["_dose"], row["_thickness"],
            row["_kernel"].casefold(),
        )
        if key not in seen:
            seen.add(key)
            unique_rows.append(row)

    image_by_thickness: dict[tuple[str, str], str] = {}
    image_by_patient: dict[str, str] = {}
    for row in sorted(unique_rows, key=lambda item: item["_dose"] != "fd"):
        image = str(row.get("img_folder", "") or "").strip()
        if not image:
            continue
        patient_key = row["_patient"].casefold()
        image_by_thickness.setdefault(
            (patient_key, row["_thickness"]), image
        )
        image_by_patient.setdefault(patient_key, image)

    cases: list[dict[str, Any]] = []
    for row in unique_rows:
        patient = row["_patient"]
        dose = row["_dose"]
        thickness = row["_thickness"]
        projection = str(row.get("proj_folder", "") or "").strip()
        if not projection:
            logger.warning(
                "Keeping %s %s %s with an empty proj_path so the batch state "
                "records it as skipped",
                patient, dose, thickness or "default",
            )
            continue
        patient_key = patient.casefold()
        image = (
            str(row.get("img_folder", "") or "").strip()
            or image_by_thickness.get((patient_key, thickness), "")
            or image_by_patient.get(patient_key, "")
        )
        if not image:
            logger.warning(
                "Keeping %s %s %s without an img_path so the batch state "
                "records the missing geometry",
                patient, dose, thickness or "default",
            )
        name_parts = [patient, dose]
        if thickness:
            name_parts.append(thickness)
        if row["_kernel"]:
            name_parts.append(row["_kernel"])
        cases.append({
            "case_name": "_".join(name_parts),
            "patient_id": patient,
            "dose": dose,
            "slice_thickness": thickness,
            "kernel": str(row["_kernel"] or selected_kernel or ""),
            "proj_folder": projection,
            "img_folder": image,
            "dicom_subfolder": _manifest_case_subfolder(
                patient, dose, thickness
            ),
        })
    if not cases:
        raise ValueError("No usable manifest rows match the dataset selection")
    return cases


def _validate_batch_options(value: Any) -> dict[str, Any]:
    """Normalize progress, resume, and failure-handling settings."""
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise ValueError("YAML 'batch' must be a mapping")
    unknown = set(value) - set(BATCH_DEFAULTS)
    if unknown:
        raise ValueError(
            "Unknown batch setting(s): "
            + ", ".join(sorted(map(str, unknown)))
        )
    options = {**BATCH_DEFAULTS, **value}
    for name in ("force_reconstruct", "continue_on_error"):
        if not isinstance(options[name], bool):
            raise ValueError(f"batch.{name} must be true or false")
    for name in ("progress_file", "state_file"):
        configured = options[name]
        if configured is not None and (
            not isinstance(configured, (str, Path))
            or not str(configured).strip()
        ):
            raise ValueError(f"batch.{name} must be a path string or null")
    return options


def _load_batch_options(path: Path) -> dict[str, Any]:
    import yaml

    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, Mapping):
        raise ValueError("Batch YAML root must be a mapping")
    return _validate_batch_options(config.get("batch", {}))


def _sidecar_path(
    configured_path: str | Path | None,
    output_root: Path,
    default_name: str,
) -> Path:
    path = (
        Path(configured_path).expanduser()
        if configured_path is not None
        else Path(default_name)
    )
    return path if path.is_absolute() else output_root / path


def _state_file_path(
    configured_path: str | Path | None,
    output_root: Path,
    method: str,
    method_count: int,
) -> Path:
    """Resolve a method-specific state file without changing its CSV schema."""
    if configured_path is None:
        return output_root / f"recon_batch_state_{method}.csv"
    text = str(configured_path)
    if "{method}" in text:
        text = text.replace("{method}", method)
    elif method_count > 1:
        configured = Path(text)
        suffix = configured.suffix or ".csv"
        stem = configured.stem if configured.suffix else configured.name
        text = str(configured.with_name(f"{stem}_{method}{suffix}"))
    return _sidecar_path(text, output_root, "")


def _write_progress(path: Path, message: str) -> None:
    timestamp = datetime.now().isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"[{timestamp}] {message}\n")


def _state_key(
    patient_id: str, dose: str, slice_thickness: str
) -> tuple[str, str, str]:
    return (
        patient_id.strip().casefold(),
        dose.strip().casefold(),
        slice_thickness.strip().casefold().replace(" ", ""),
    )


def _load_reconstruction_state(
    path: Path,
) -> dict[tuple[str, str, str], dict[str, str]]:
    """Load a prepare_mayo_kat_pair-compatible resume CSV."""
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = (
            set(STATE_FIELDS) - {"slice_thickness"}
        ) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"Resume state {path} is missing columns: "
                + ", ".join(sorted(missing))
            )
        state: dict[tuple[str, str, str], dict[str, str]] = {}
        for row_number, row in enumerate(reader, start=2):
            patient = str(row.get("patient_id", "") or "").strip()
            dose = str(row.get("dose", "") or "").strip()
            thickness = str(
                row.get("slice_thickness", "") or ""
            ).strip()
            if not patient:
                raise ValueError(
                    f"Invalid empty patient_id in {path}, row {row_number}"
                )
            key = _state_key(patient, dose, thickness)
            if key in state:
                raise ValueError(
                    "Duplicate patient_id/dose/slice_thickness in resume "
                    f"state: {patient}_{dose}_{thickness}"
                )
            state[key] = {
                field: str(row.get(field, "") or "")
                for field in STATE_FIELDS
            }
    return state


def _write_reconstruction_state(
    path: Path,
    state: Mapping[tuple[str, str, str], Mapping[str, str]],
) -> None:
    """Atomically replace one method's resume state CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=STATE_FIELDS)
        writer.writeheader()
        for key in sorted(state):
            writer.writerow(
                {field: state[key].get(field, "") for field in STATE_FIELDS}
            )
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _state_row(
    *,
    patient_id: str,
    dose: str,
    slice_thickness: str,
    status: str,
    output_path: Path,
    started_at: str = "",
    finished_at: str = "",
    error: str = "",
) -> dict[str, str]:
    return {
        "patient_id": patient_id,
        "dose": dose,
        "slice_thickness": slice_thickness,
        "status": status,
        "output_path": str(output_path.expanduser().resolve()),
        "started_at": started_at,
        "finished_at": finished_at,
        "error": error,
    }


def _has_reconstruction_output(path: Path) -> bool:
    if path.is_file():
        return path.stat().st_size > 0
    return path.is_dir() and any(child.is_file() for child in path.iterdir())


def _case_identity(
    case_name: str, args: SimpleNamespace
) -> tuple[str, str, str]:
    patient = str(getattr(args, "patient_id", "") or case_name).strip()
    dose = str(getattr(args, "dose", "") or "").strip().casefold()
    thickness = str(
        getattr(args, "slice_thickness", "") or ""
    ).strip().casefold().replace(" ", "")
    return patient, dose, thickness


def _expected_reconstruction_output(
    args: SimpleNamespace, method: str
) -> Path:
    directory = _method_output_dir(
        args.output_dir, method, args.dicom_subfolder
    )
    return (
        directory
        if getattr(args, "save_dicom", False)
        else directory / "reconstruction.tiff"
    )


def load_batch(path: Path) -> tuple[Mapping[str, Any], list[Mapping[str, Any]]]:
    import yaml

    if not path.is_file():
        raise FileNotFoundError(f"Batch YAML does not exist: {path}")
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, Mapping):
        raise ValueError("Batch YAML root must be a mapping")
    unknown_sections = set(config) - {"defaults", "cases", "dataset", "batch"}
    if unknown_sections:
        raise ValueError(
            "Unknown reconstruction YAML section(s): "
            + ", ".join(sorted(map(str, unknown_sections)))
        )
    defaults = config.get("defaults", {})
    if not isinstance(defaults, Mapping):
        raise ValueError("YAML 'defaults' must be a mapping")
    _validate_batch_options(config.get("batch", {}))
    dataset_config = config.get("dataset")
    explicit_cases = config.get("cases")
    if dataset_config is not None and explicit_cases is not None:
        raise ValueError("Define either YAML 'dataset' or 'cases', not both")
    if dataset_config is not None:
        if not isinstance(dataset_config, Mapping):
            raise ValueError("YAML 'dataset' must be a mapping")
        cases = _manifest_cases(dataset_config)
    else:
        cases = explicit_cases
        if not isinstance(cases, list) or not cases:
            raise ValueError("YAML 'cases' must be a non-empty list")
    if not all(isinstance(case, Mapping) for case in cases):
        raise ValueError("Every item in YAML 'cases' must be a mapping")
    return defaults, cases


def describe_case(args: SimpleNamespace, methods: set[str]) -> str:
    calibration_info = hu_calibration_settings(args)
    calibration = calibration_info["method"]
    if calibration == "manual-linear":
        calibration += f"(a={calibration_info['a']}, b={calibration_info['b']})"
    return (
        f"projection folder={args.proj_folder!r}, output={args.output_dir!r}, "
        f"reconstruction subfolder={args.dicom_subfolder!r}, "
        f"report subfolder={args.report_subfolder!r}, "
        f"methods={','.join(sorted(methods))}, "
        f"projection downsample={args.projection_downsample_factor}, "
        f"stream filtering={args.stream_filtering}, "
        f"accelerated={args.accelerated}, "
        f"slice range (1-based inclusive)={getattr(args, 'slice_range', None)}, "
        f"HU calibration={calibration}"
    )


def _method_output_dir(
    output_root: str | Path, method: str, case_subfolder: str
) -> Path:
    """Resolve one safe method-specific reconstruction or report directory."""
    relative = Path(str(case_subfolder))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("dicom_subfolder must be a relative path without '..'")
    prefix = METHOD_FOLDER_PREFIX[method]
    if not relative.parts:
        return Path(output_root) / prefix
    return Path(output_root) / prefix / relative


def _default_report_subfolder(dicom_subfolder: str) -> str:
    """Derive a sibling report path when YAML does not provide one."""
    relative = Path(str(dicom_subfolder))
    if not relative.parts:
        return "report"
    return str(
        Path(*relative.parts[:-1], f"{relative.parts[-1]}_report")
    )


def _cuda_memory_start(device_name: str) -> tuple[Any | None, dict[str, int]]:
    """Reset CUDA peak statistics and return the measurement baseline."""
    try:
        import torch
    except ImportError:
        return None, {}
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None, {}
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    return device, {
        "baseline_allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "baseline_reserved_bytes": int(torch.cuda.memory_reserved(device)),
    }


def _write_gpu_memory_log(
    output_dir: Path,
    method: str,
    device: Any | None,
    baseline: Mapping[str, int],
    elapsed_seconds: float,
    status: str,
    case_metadata: Mapping[str, Any] | None = None,
) -> None:
    """Append peak CUDA memory statistics for one reconstruction method."""
    output_dir.mkdir(parents=True, exist_ok=True)
    values: dict[str, Any] = {
        "method": method,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "status": status,
        "elapsed_seconds": float(elapsed_seconds),
        "gpu_available": device is not None,
    }
    if case_metadata:
        values.update(
            (name, case_metadata[name])
            for name in (
                "case_name",
                "patient_id",
                "dose",
                "slice_thickness",
                "kernel",
            )
            if case_metadata.get(name) not in (None, "")
        )
    if device is not None:
        import torch

        torch.cuda.synchronize(device)
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
        baseline_allocated = int(baseline["baseline_allocated_bytes"])
        baseline_reserved = int(baseline["baseline_reserved_bytes"])
        values.update(
            device=str(device),
            device_name=torch.cuda.get_device_name(device),
            baseline_allocated_bytes=baseline_allocated,
            baseline_reserved_bytes=baseline_reserved,
            peak_allocated_bytes=peak_allocated,
            peak_reserved_bytes=peak_reserved,
            incremental_peak_allocated_bytes=max(
                0, peak_allocated - baseline_allocated
            ),
            incremental_peak_reserved_bytes=max(
                0, peak_reserved - baseline_reserved
            ),
        )
    lines = ["GPU memory usage"]
    for key, value in values.items():
        lines.append(f"{key}: {value}")
        if key.endswith("_bytes"):
            lines.append(f"{key.removesuffix('_bytes')}_mib: {value / 2**20:.3f}")
    lines.append("")
    with (output_dir / "gpu_memory.log").open("a", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    if device is None:
        logger.info("%s GPU memory: CUDA was not used", method)
    else:
        logger.info(
            "%s GPU memory: peak allocated %.1f MiB, peak reserved %.1f MiB",
            method,
            values["peak_allocated_bytes"] / 2**20,
            values["peak_reserved_bytes"] / 2**20,
        )


def _run_method_with_metrics(
    method: str,
    args: SimpleNamespace,
    callback,
) -> None:
    """Run one reconstruction and always record elapsed time and GPU memory."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device, baseline = _cuda_memory_start(str(args.device))
    started = time.perf_counter()
    status = "completed"
    try:
        callback()
    except Exception as error:
        status = f"failed: {type(error).__name__}: {error}"
        raise
    finally:
        elapsed = time.perf_counter() - started
        _write_gpu_memory_log(
            output_dir,
            method,
            device,
            baseline,
            elapsed,
            status,
            {
                name: getattr(args, name, None)
                for name in (
                    "case_name",
                    "patient_id",
                    "dose",
                    "slice_thickness",
                    "kernel",
                )
            },
        )


def _select_reconstruction_slices(loaded, bounds):
    """Restrict output coordinates, never projection geometry or physical origin."""
    if bounds is None:
        return loaded
    start, stop = slice_bounds({"slice_range": bounds}, loaded.volume_shape[0])
    selected = copy.copy(loaded)
    selected.geometry = copy.copy(loaded.geometry)
    if len(loaded.geometry.z_coord) != loaded.volume_shape[0]:
        raise ValueError("Reconstruction z_coord length does not match volume depth")
    selected.geometry.z_coord = loaded.geometry.z_coord[start:stop].copy()
    selected.geometry.batch_slice_bounds = (start, stop)
    selected.geometry.batch_full_volume_depth = loaded.volume_shape[0]
    selected.volume_shape = (stop - start, *loaded.volume_shape[1:])
    if loaded.reference_images is not None:
        selected.reference_images = loaded.reference_images[start:stop]
    logger.info("Selecting ImageJ slices %d through %d inclusive: %d slices; physical z endpoints=%s, %s",
                bounds[0], bounds[1], stop - start,
                selected.geometry.z_coord[0], selected.geometry.z_coord[-1])
    return selected


def _selection_matches(args, output, report_dir):
    directory = output if getattr(args, "save_dicom", False) else output.parent
    marker = Path(report_dir) / "slice_selection.json"
    # Read older outputs for compatibility; new files belong only in reports.
    if not marker.exists():
        marker = directory / "slice_selection.json"
    requested = getattr(args, "slice_range", None)
    if not marker.exists():
        return requested is None
    try:
        return json.loads(marker.read_text(encoding="utf-8"))["slice_range"] == requested
    except (ValueError, KeyError, OSError):
        return False


def run_reconstruction(
    args: SimpleNamespace,
    methods: set[str],
    *,
    continue_on_error: bool = False,
    verify_output: bool = False,
    method_start_callback=None,
    method_result_callback=None,
) -> dict[str, Exception]:
    """Run selected methods, optionally isolating failures method by method."""
    loaded = load_reconstruction_scan(
        args.proj_folder,
        img_folder=args.img_folder,
        read_img_number=args.read_img_number,
        reverse_projection_order=args.if_reverse_projection_order,
        projection_downsample_factor=args.projection_downsample_factor,
        image_shape=getattr(args, "image_shape", None),
        image_position_first=getattr(args, "image_position_first", None),
        image_position_last=getattr(args, "image_position_last", None),
        z_pixel_spacing=getattr(args, "z_pixel_spacing", None),
        table_height=getattr(args, "table_height", None),
        reconstruction_target_center=getattr(
            args, "reconstruction_target_center", None
        ),
        pixel_spacing=getattr(args, "pixel_spacing", None),
    )
    loaded = _select_reconstruction_slices(loaded, getattr(args, "slice_range", None))
    logger.info(
        "Loaded %d projections; reconstruction shape=%s, projection shape=%s",
        loaded.sinogram.shape[0], loaded.volume_shape, loaded.sinogram.shape,
    )
    base_subfolder = args.dicom_subfolder
    report_subfolder = (
        args.report_subfolder
        if args.report_subfolder
        else _default_report_subfolder(base_subfolder)
    )
    base_output_dir = args.output_dir
    had_reconstruction_output_dir = hasattr(args, "reconstruction_output_dir")
    original_reconstruction_output_dir = getattr(
        args, "reconstruction_output_dir", None
    )

    def configure_method(method: str) -> Path:
        report_dir = _method_output_dir(
            base_output_dir, method, report_subfolder
        )
        reconstruction_dir = _method_output_dir(
            base_output_dir, method, base_subfolder
        )
        if report_dir.resolve() == reconstruction_dir.resolve():
            raise ValueError(
                "report_subfolder and dicom_subfolder must resolve to different "
                f"directories for method {method}"
            )
        args.output_dir = str(report_dir)
        args.reconstruction_output_dir = str(reconstruction_dir)
        return reconstruction_dir

    failures: dict[str, Exception] = {}
    try:
        for method in METHOD_ORDER:
            if method not in methods:
                continue
            reconstruction_dir = configure_method(method)
            expected_output = (
                reconstruction_dir
                if getattr(args, "save_dicom", False)
                else reconstruction_dir / "reconstruction.tiff"
            )
            if method == "katsevich":
                from .recon_kat import kat_recon

                callback = lambda: kat_recon(
                    loaded.sinogram, loaded.volume_shape, loaded.geometry, args,
                    proj_parser=loaded.proj_parser,
                )
            elif method == "rebin":
                from .recon_rebin_fanbeam_curved import run_curved_fanbeam_recon

                callback = lambda: run_curved_fanbeam_recon(
                    loaded.sinogram, loaded.geometry, args
                )
            elif method == "wfbp":
                from .recon_wfbp import run_wfbp

                callback = lambda: run_wfbp(
                    loaded.sinogram, loaded.volume_shape, loaded.geometry, args
                )
            else:
                from .recon_fdk import run_custom_fdk

                callback = lambda: run_custom_fdk(
                    loaded.sinogram, loaded.volume_shape, loaded.geometry, args
                )
            if method_start_callback is not None:
                method_start_callback(method, expected_output)
            try:
                # Export before measurement so plotting does not affect reconstruction metrics.
                from .filter_window_report import export_filter_window
                export_filter_window(method, args, loaded.geometry)
                def run_and_verify() -> None:
                    if _has_reconstruction_output(expected_output) and not _selection_matches(args, expected_output, args.output_dir):
                        raise ValueError("Existing output has a different or unknown slice range; use a new output_dir or dicom_subfolder to avoid mixing volumes")
                    callback()
                    bounds = getattr(args, "slice_range", None)
                    if bounds is not None:
                        report_dir = Path(args.output_dir)
                        report_dir.mkdir(parents=True, exist_ok=True)
                        (report_dir / "slice_selection.json").write_text(json.dumps({
                            "slice_range": bounds, "indexing": "1-based-inclusive",
                            "slice_numbers": list(range(bounds[0], bounds[1] + 1)),
                            "z_coordinates_mm": [float(z) for z in loaded.geometry.z_coord],
                        }, indent=2), encoding="utf-8")
                    if verify_output and not _has_reconstruction_output(
                        expected_output
                    ):
                        raise RuntimeError(
                            "Reconstruction returned without saved files: "
                            f"{expected_output}"
                        )

                _run_method_with_metrics(method, args, run_and_verify)
            except Exception as error:
                failures[method] = error
                if method_result_callback is not None:
                    method_result_callback(method, expected_output, error)
                if not continue_on_error:
                    raise
            else:
                if method_result_callback is not None:
                    method_result_callback(method, expected_output, None)
    finally:
        args.output_dir = base_output_dir
        args.dicom_subfolder = base_subfolder
        if had_reconstruction_output_dir:
            args.reconstruction_output_dir = original_reconstruction_output_dir
        elif hasattr(args, "reconstruction_output_dir"):
            delattr(args, "reconstruction_output_dir")
        del loaded
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    return failures


def run_batch(
    config_path: Path, *, dry_run: bool = False
) -> dict[str, int]:
    defaults, raw_cases = load_batch(config_path)
    cases = [prepare_case(case, defaults) for case in raw_cases]
    batch_options = _load_batch_options(config_path)
    all_methods = {
        method for _, methods, _ in cases for method in methods
    }
    output_root = Path(cases[0][2].output_dir).expanduser()
    progress_path = _sidecar_path(
        batch_options["progress_file"],
        output_root,
        "recon_batch_progress.txt",
    )
    state_paths = {
        method: _state_file_path(
            batch_options["state_file"],
            output_root,
            method,
            len(all_methods),
        )
        for method in all_methods
    }
    states = {
        method: _load_reconstruction_state(state_paths[method])
        for method in all_methods
    }
    task_keys: set[tuple[str, tuple[str, str, str]]] = set()
    for case_name, methods, args in cases:
        identity = _case_identity(case_name, args)
        key = _state_key(*identity)
        for method in methods:
            task_key = (method, key)
            if task_key in task_keys:
                raise ValueError(
                    "Duplicate reconstruction resume identity for method "
                    f"{method}: patient_id={identity[0]!r}, "
                    f"dose={identity[1]!r}, "
                    f"slice_thickness={identity[2]!r}"
                )
            task_keys.add(task_key)

    summary = {
        "successful": 0,
        "resumed": 0,
        "failed": 0,
        "skipped": 0,
    }
    if not dry_run:
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path.write_text(
            (
                f"[{datetime.now().isoformat(timespec='seconds')}] START "
                f"config={config_path} cases={len(cases)} "
                f"methods={','.join(sorted(all_methods))} "
                f"output_dir={output_root} "
                f"force_reconstruct={batch_options['force_reconstruct']}\n"
            ),
            encoding="utf-8",
        )

    logger.info(
        "Starting reconstruction batch: %d case(s), methods=%s",
        len(cases),
        ",".join(sorted(all_methods)),
    )
    abort_batch = False
    for index, (case_name, methods, args) in enumerate(cases, start=1):
        logger.info("[%d/%d] Starting: %s", index, len(cases), case_name)
        logger.info("  %s", describe_case(args, methods))
        patient, dose, thickness = _case_identity(case_name, args)
        key = _state_key(patient, dose, thickness)
        case_label = " ".join(
            value for value in (patient, dose, thickness) if value
        )
        pending_methods: set[str] = set()
        for method in METHOD_ORDER:
            if method not in methods:
                continue
            expected_output = _expected_reconstruction_output(args, method)
            previous = states[method].get(key)
            is_complete = (
                not batch_options["force_reconstruct"]
                and previous is not None
                and previous.get("status") == "success"
                and _has_reconstruction_output(expected_output)
                and _selection_matches(args, expected_output, _method_output_dir(
                    args.output_dir, method,
                    args.report_subfolder or _default_report_subfolder(args.dicom_subfolder),
                ))
            )
            if is_complete:
                message = (
                    f"{case_label} {method} ALREADY COMPLETE: skipping "
                    f"existing output {expected_output}"
                )
                logger.info(message)
                if not dry_run:
                    _write_progress(progress_path, message)
                summary["resumed"] += 1
                continue
            if (
                not batch_options["force_reconstruct"]
                and previous is not None
                and previous.get("status") == "success"
            ):
                logger.warning(
                    "%s %s is marked successful but output is missing or "
                    "empty; reconstructing",
                    case_label,
                    method,
                )
            pending_methods.add(method)

        if dry_run:
            logger.info(
                "[%d/%d] Dry run completed: %s; pending methods=%s",
                index,
                len(cases),
                case_name,
                ",".join(sorted(pending_methods)) or "none",
            )
            continue
        if not pending_methods:
            continue
        if not str(args.proj_folder or "").strip():
            timestamp = datetime.now().isoformat(timespec="seconds")
            for method in pending_methods:
                output = _expected_reconstruction_output(args, method)
                states[method][key] = _state_row(
                    patient_id=patient,
                    dose=dose,
                    slice_thickness=thickness,
                    status="skipped",
                    output_path=output,
                    started_at=timestamp,
                    finished_at=timestamp,
                    error="manifest proj_path is empty",
                )
                _write_reconstruction_state(state_paths[method], states[method])
                message = (
                    f"{case_label} {method} SKIPPED: manifest proj_path is empty"
                )
                logger.warning(message)
                _write_progress(progress_path, message)
                summary["skipped"] += 1
            continue

        started_at: dict[str, str] = {}
        finished_methods: set[str] = set()

        def method_started(method: str, output: Path) -> None:
            timestamp = datetime.now().isoformat(timespec="seconds")
            started_at[method] = timestamp
            states[method][key] = _state_row(
                patient_id=patient,
                dose=dose,
                slice_thickness=thickness,
                status="running",
                output_path=output,
                started_at=timestamp,
            )
            _write_reconstruction_state(state_paths[method], states[method])
            _write_progress(progress_path, f"{case_label} {method} START")

        def method_finished(
            method: str, output: Path, error: Exception | None
        ) -> None:
            finished_methods.add(method)
            finished_at = datetime.now().isoformat(timespec="seconds")
            if error is None:
                states[method][key] = _state_row(
                    patient_id=patient,
                    dose=dose,
                    slice_thickness=thickness,
                    status="success",
                    output_path=output,
                    started_at=started_at.get(method, finished_at),
                    finished_at=finished_at,
                )
                _write_reconstruction_state(state_paths[method], states[method])
                _write_progress(
                    progress_path,
                    f"{case_label} {method} SUCCESS output={output}",
                )
                summary["successful"] += 1
                return
            error_text = f"{type(error).__name__}: {error}"
            states[method][key] = _state_row(
                patient_id=patient,
                dose=dose,
                slice_thickness=thickness,
                status="failed",
                output_path=output,
                started_at=started_at.get(method, finished_at),
                finished_at=finished_at,
                error=error_text,
            )
            _write_reconstruction_state(state_paths[method], states[method])
            formatted_traceback = "".join(
                traceback.format_exception(
                    type(error), error, error.__traceback__
                )
            ).rstrip()
            _write_progress(
                progress_path,
                f"{case_label} {method} FAILED {error_text}\n"
                f"{formatted_traceback}",
            )
            logger.error(
                "[%d/%d] Failed: %s %s: %s",
                index,
                len(cases),
                case_name,
                method,
                error,
                exc_info=(type(error), error, error.__traceback__),
            )
            summary["failed"] += 1

        try:
            run_reconstruction(
                args,
                pending_methods,
                continue_on_error=batch_options["continue_on_error"],
                verify_output=True,
                method_start_callback=method_started,
                method_result_callback=method_finished,
            )
        except Exception as exc:
            for method in pending_methods - finished_methods:
                output = _expected_reconstruction_output(args, method)
                method_finished(method, output, exc)
            if not batch_options["continue_on_error"]:
                abort_batch = True
        logger.info("[%d/%d] Completed: %s", index, len(cases), case_name)
        if abort_batch:
            break

    if not dry_run:
        _write_progress(
            progress_path,
            "DONE "
            + " ".join(
                f"{name}={value}" for name, value in summary.items()
            ),
        )
    logger.info(
        "Reconstruction batch completed: %d successful, %d resumed, "
        "%d failed, %d skipped",
        summary["successful"],
        summary["resumed"],
        summary["failed"],
        summary["skipped"],
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Batch reconstruction YAML")
    parser.add_argument("--dry-run", action="store_true", help="Validate cases without reconstructing")
    add_logging_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    defaults, cases = load_batch(args.config)
    first_output_dir = cases[0].get(
        "output_dir",
        defaults.get("output_dir", RECON_DEFAULTS["output_dir"]),
    )
    log_path = configure_logging_from_args(
        args,
        default_log_file=Path(first_output_dir) / "katnet.log",
    )
    if log_path is not None:
        logger.info("Diagnostic log: %s", log_path)
    run_batch(args.config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
