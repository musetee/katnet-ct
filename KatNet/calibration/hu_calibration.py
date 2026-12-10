"""Linear HU calibration of a reconstruction from two cylindrical ROIs.

The calibrated reconstruction is ``a * reconstruction + b``. ``a`` and ``b`` map the mean of
two ROIs in the reconstruction (for example soft tissue and air) onto the same ROIs in the
vendor reference images. Use it for reconstructions whose raw values are not in HU, such as
Helical FDK and Rebin+FBP run with ``no_hu_calibration: true`` and ``save_dicom: false``.

Fit factors on calibration cases and save the calibrated images (DICOM or TIFF):

  python -m KatNet.calibration.hu_calibration --config configs/hu_calibration/fdk_fit.yaml

Apply saved factors to other cases (``factor_case`` picks the CSV row to use):

  python -m KatNet.calibration.hu_calibration --config configs/hu_calibration/fdk_apply.yaml

One case from the command line:

  python -m KatNet.calibration.hu_calibration --case-name L110 \
      --reconstruction-path outputs/fdk/L110/fd/reconstruction.tiff \
      --reference-path <vendor image folder> --output-file outputs/fdk_calibrated/factors.csv \
      --roi-1-begin 25 --roi-1-center 170 255 --roi-1-diameter 100 \
      --roi-2-begin 25 --roi-2-center 60 55 --roi-2-diameter 100 \
      --save-dicom --saving-folder outputs/fdk_calibrated/L110/fd

ROI centres are ``[x, y]`` in pixels; ``roi_*_begin`` is the first slice and ``roi_depth``
the number of slices averaged.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class CalibrationCase:
    case_name: str
    reconstruction_path: Path
    reference_path: Path | None = None
    output_file: Path | None = None
    roi_1_begin: int = 0
    roi_2_begin: int = 200
    roi_1_diameter: float = 256.0
    roi_1_center: tuple[float, float] = (256.0, 256.0)  # (x, y)
    roi_2_diameter: float = 256.0
    roi_2_center: tuple[float, float] = (256.0, 256.0)  # (x, y)
    roi_depth: int = 5
    save_calibration: bool = False
    save_dicom: bool = False
    saving_folder: Path | None = None
    calibration_factor_file: Path | None = None
    factor_case: str | None = None  # CSV row to apply; defaults to case_name


def _dicom_sort_key(path: Path) -> tuple[Any, ...]:
    import pydicom

    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True)
        if hasattr(ds, "InstanceNumber"):
            return (0, int(ds.InstanceNumber), path.name.lower())
        if hasattr(ds, "ImagePositionPatient"):
            return (1, float(ds.ImagePositionPatient[2]), path.name.lower())
    except Exception:
        pass
    try:
        return (2, int(path.stem), path.name.lower())
    except ValueError:
        return (3, path.name.lower())


def discover_dicom_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"DICOM folder does not exist: {folder}")
    files = [path for path in folder.iterdir() if path.is_file()]
    if not files and (folder / "dicom").is_dir():
        files = [path for path in (folder / "dicom").iterdir() if path.is_file()]
    files = sorted(files, key=_dicom_sort_key)
    if not files:
        raise ValueError(f"No DICOM files found in: {folder}")
    return files


def load_reference_volume(folder: Path) -> np.ndarray:
    import pydicom

    slices = []
    expected_shape = None
    for path in discover_dicom_files(folder):
        ds = pydicom.dcmread(str(path))
        image = ds.pixel_array.astype(np.float64)
        image = image * float(getattr(ds, "RescaleSlope", 1.0))
        image += float(getattr(ds, "RescaleIntercept", 0.0))
        if expected_shape is None:
            expected_shape = image.shape
        elif image.shape != expected_shape:
            raise ValueError(f"Inconsistent DICOM image shape in {path}: {image.shape} != {expected_shape}")
        slices.append(image)
    return np.stack(slices, axis=0)


def load_reconstruction(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Reconstruction TIFF does not exist: {path}")
    import tifffile

    volume = np.asarray(tifffile.imread(path), dtype=np.float64)
    if volume.ndim == 2:
        volume = volume[np.newaxis, ...]
    if volume.ndim != 3:
        raise ValueError(f"Reconstruction must be a 2-D or 3-D TIFF, got shape {volume.shape}")
    return volume


def cylindrical_roi_mean(
    volume: np.ndarray,
    begin: int,
    depth: int,
    center: tuple[float, float],
    diameter: float,
) -> float:
    if depth <= 0 or diameter <= 0:
        raise ValueError("ROI depth and diameter must be positive")
    end = begin + depth
    if begin < 0 or end > volume.shape[0]:
        raise IndexError(f"ROI slices [{begin}, {end}) exceed volume depth {volume.shape[0]}")
    x, y = center
    rows, cols = volume.shape[1:]
    yy, xx = np.ogrid[:rows, :cols]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= (diameter / 2.0) ** 2
    if not np.any(mask):
        raise ValueError(f"Circular ROI does not overlap an image of shape {(rows, cols)}")
    values = volume[begin:end, :, :][:, mask]
    if not np.all(np.isfinite(values)):
        raise ValueError("ROI contains NaN or infinite values")
    return float(values.mean())


def calculate_case(
    case: CalibrationCase,
    reconstruction: np.ndarray | None = None,
    reference: np.ndarray | None = None,
) -> dict[str, Any]:
    if case.reference_path is None:
        raise ValueError("reference_path is required to calculate calibration factors")
    if reconstruction is None:
        reconstruction = load_reconstruction(case.reconstruction_path)
    if reference is None:
        reference = load_reference_volume(case.reference_path)
    if reconstruction.shape[1:] != reference.shape[1:]:
        raise ValueError(
            f"In-plane shapes differ: reconstruction {reconstruction.shape[1:]}, "
            f"reference {reference.shape[1:]}"
        )
    rec_1 = cylindrical_roi_mean(
        reconstruction, case.roi_1_begin, case.roi_depth,
        case.roi_1_center, case.roi_1_diameter,
    )
    rec_2 = cylindrical_roi_mean(
        reconstruction, case.roi_2_begin, case.roi_depth,
        case.roi_2_center, case.roi_2_diameter,
    )
    ref_1 = cylindrical_roi_mean(
        reference, case.roi_1_begin, case.roi_depth,
        case.roi_1_center, case.roi_1_diameter,
    )
    ref_2 = cylindrical_roi_mean(
        reference, case.roi_2_begin, case.roi_depth,
        case.roi_2_center, case.roi_2_diameter,
    )
    denominator = rec_1 - rec_2
    if np.isclose(denominator, 0.0):
        raise ValueError("The two reconstruction ROI means are equal; a unique calibration line cannot be fitted")
    a = (ref_1 - ref_2) / denominator
    b = ref_1 - a * rec_1
    return {
        "case_name": case.case_name,
        "reconstruction_path": str(case.reconstruction_path),
        "reference_path": str(case.reference_path),
        "a": a,
        "b": b,
        "reference_value_1": ref_1,
        "reconstruction_value_1": rec_1,
        "reference_value_2": ref_2,
        "reconstruction_value_2": rec_2,
    }


CSV_FIELDS = [
    "case_name", "reconstruction_path", "reference_path", "a", "b",
    "reference_value_1", "reconstruction_value_1", "reference_value_2", "reconstruction_value_2",
]


def append_result(output_file: Path, result: Mapping[str, Any]) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not output_file.exists() or output_file.stat().st_size == 0
    with output_file.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow({field: result[field] for field in CSV_FIELDS})


def load_calibration_factors(path: Path, case_name: str) -> tuple[float, float]:
    """Return the most recently appended factors for an exact case-name match."""
    if not path.is_file():
        raise FileNotFoundError(f"Calibration factor CSV does not exist: {path}")
    match: tuple[float, float] | None = None
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"case_name", "a", "b"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Calibration factor CSV must contain columns: {', '.join(sorted(required))}")
        for row in reader:
            if row["case_name"] == case_name:
                try:
                    match = (float(row["a"]), float(row["b"]))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid a or b for case '{case_name}' in {path}") from exc
    if match is None:
        raise KeyError(f"Case '{case_name}' was not found in calibration factor CSV: {path}")
    if not np.all(np.isfinite(match)):
        raise ValueError(f"Calibration factors for case '{case_name}' must be finite")
    return match


def case_from_mapping(data: Mapping[str, Any], defaults: Mapping[str, Any] | None = None) -> CalibrationCase:
    values = {**(defaults or {}), **data}
    legacy_roi_keys = [key for key in ("roi_center", "roi_diameter") if key in values]
    if legacy_roi_keys:
        raise ValueError(
            "Shared ROI field(s) are no longer supported: "
            + ", ".join(legacy_roi_keys)
            + ". Use roi_1_center/roi_1_diameter and roi_2_center/roi_2_diameter."
        )
    apply_existing = bool(values.get("calibration_factor_file"))
    required = ["case_name", "reconstruction_path"]
    if not apply_existing:
        required.extend(("reference_path", "output_file"))
    missing = [key for key in required if not values.get(key)]
    if missing:
        raise ValueError(f"Missing case field(s): {', '.join(missing)}")
    centers = {
        "roi_1_center": values.get("roi_1_center", (256, 256)),
        "roi_2_center": values.get("roi_2_center", (256, 256)),
    }
    for name, center in centers.items():
        if not isinstance(center, Sequence) or isinstance(center, (str, bytes)) or len(center) != 2:
            raise ValueError(f"{name} must contain [x, y]")
    diameters = {
        "roi_1_diameter": float(values.get("roi_1_diameter", 256)),
        "roi_2_diameter": float(values.get("roi_2_diameter", 256)),
    }
    for name, diameter in diameters.items():
        if not np.isfinite(diameter) or diameter <= 0:
            raise ValueError(f"{name} must be a positive finite number")
    save_calibration = values.get("save_calibration", False)
    if not isinstance(save_calibration, bool):
        raise ValueError("save_calibration must be true or false")
    save_dicom = values.get("save_dicom", False)
    if not isinstance(save_dicom, bool):
        raise ValueError("save_dicom must be true or false")
    if (save_calibration or save_dicom or apply_existing) and not values.get("saving_folder"):
        raise ValueError("saving_folder is required when saving calibrated images")
    return CalibrationCase(
        case_name=str(values["case_name"]),
        reconstruction_path=Path(values["reconstruction_path"]),
        reference_path=Path(values["reference_path"]) if values.get("reference_path") else None,
        output_file=Path(values["output_file"]) if values.get("output_file") else None,
        roi_1_begin=int(values.get("roi_1_begin", 0)),
        roi_2_begin=int(values.get("roi_2_begin", 200)),
        roi_1_diameter=diameters["roi_1_diameter"],
        roi_1_center=(float(centers["roi_1_center"][0]), float(centers["roi_1_center"][1])),
        roi_2_diameter=diameters["roi_2_diameter"],
        roi_2_center=(float(centers["roi_2_center"][0]), float(centers["roi_2_center"][1])),
        roi_depth=int(values.get("roi_depth", 5)),
        save_calibration=save_calibration,
        save_dicom=save_dicom,
        saving_folder=Path(values["saving_folder"]) if values.get("saving_folder") else None,
        calibration_factor_file=(Path(values["calibration_factor_file"]) if apply_existing else None),
        factor_case=str(values["factor_case"]) if values.get("factor_case") else None,
    )


def run_case(case: CalibrationCase) -> dict[str, Any]:
    reconstruction = load_reconstruction(case.reconstruction_path)
    if case.calibration_factor_file is not None:
        a, b = load_calibration_factors(case.calibration_factor_file, case.factor_case or case.case_name)
        result: dict[str, Any] = {
            "case_name": case.case_name,
            "reconstruction_path": str(case.reconstruction_path),
            "a": a,
            "b": b,
        }
        should_save = True
        print(f"  Loaded calibration factors: a={a:.12g}, b={b:.12g}", flush=True)
    else:
        if case.reference_path is None or case.output_file is None:
            raise ValueError("reference_path and output_file are required to calculate calibration factors")
        reference = load_reference_volume(case.reference_path)
        result = calculate_case(case, reconstruction, reference)
        append_result(case.output_file, result)
        should_save = case.save_calibration or case.save_dicom
    if should_save:
        if case.saving_folder is None:
            raise ValueError("saving_folder is required when saving calibrated images")
        case.saving_folder.mkdir(parents=True, exist_ok=True)
        calibrated = result["a"] * reconstruction + result["b"]
        if case.save_dicom:
            from KatNet.io import _save_dicom_volume

            calibrated_path = case.saving_folder # / case.case_name
            _save_dicom_volume(
                calibrated.astype(np.float32), calibrated_path,
                prefix=case.case_name,
            )
            result["calibrated_path"] = str(calibrated_path)
            result["calibrated_format"] = "dicom"
            print(f"  Saved calibrated DICOM series: {calibrated_path}", flush=True)
        else:
            import tifffile

            calibrated_path = case.saving_folder / case.reconstruction_path.name
            tifffile.imwrite(calibrated_path, calibrated.astype(np.float32))
            result["calibrated_path"] = str(calibrated_path)
            result["calibrated_format"] = "tiff"
            print(f"  Saved calibrated TIFF: {calibrated_path}", flush=True)
    return result


def run_batch(path: Path) -> list[dict[str, Any]]:
    import yaml

    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, Mapping) or not isinstance(config.get("cases"), list):
        raise ValueError("Batch YAML must be a mapping containing a 'cases' list")
    defaults = config.get("defaults", {})
    if not isinstance(defaults, Mapping):
        raise ValueError("YAML 'defaults' must be a mapping")
    cases = config["cases"]
    results = []
    print(f"Starting calibration batch: {len(cases)} case(s)", flush=True)
    for index, item in enumerate(cases, start=1):
        case = case_from_mapping(item, defaults)
        print(f"[{index}/{len(cases)}] Starting: {case.case_name}", flush=True)
        try:
            result = run_case(case)
        except Exception as exc:
            print(f"[{index}/{len(cases)}] Failed: {case.case_name}: {exc}", flush=True)
            raise
        results.append(result)
        print(
            f"[{index}/{len(cases)}] Completed: {case.case_name} "
            f"(a={result['a']:.12g}, b={result['b']:.12g})",
            flush=True,
        )
    print("Calibration batch completed", flush=True)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="YAML file containing batch cases")
    parser.add_argument("--reconstruction-path", type=Path)
    parser.add_argument("--reference-path", type=Path)
    parser.add_argument("--case-name")
    parser.add_argument("--output-file", type=Path)
    parser.add_argument(
        "--calibration-factor-file",
        type=Path,
        help="CSV containing case_name, a, and b; skips reference-based factor calculation",
    )
    parser.add_argument(
        "--factor-case",
        help="Row of --calibration-factor-file to apply (default: --case-name)",
    )
    parser.add_argument("--roi-1-begin", type=int, default=0)
    parser.add_argument("--roi-2-begin", type=int, default=200)
    parser.add_argument("--roi-1-diameter", type=float, default=256)
    parser.add_argument("--roi-1-center", nargs=2, type=float, metavar=("X", "Y"), default=(256, 256))
    parser.add_argument("--roi-2-diameter", type=float, default=256)
    parser.add_argument("--roi-2-center", nargs=2, type=float, metavar=("X", "Y"), default=(256, 256))
    parser.add_argument("--roi-depth", type=int, default=5)
    parser.add_argument(
        "--save-calibration",
        action="store_true",
        help="Apply the calculated factors and save the calibrated images",
    )
    parser.add_argument(
        "--save-dicom",
        action="store_true",
        help="Save calibrated images as a DICOM series instead of a TIFF stack",
    )
    parser.add_argument(
        "--saving-folder",
        type=Path,
        help="Folder for calibrated TIFF or DICOM output (required when saving or applying factor CSV values)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.config:
        results = run_batch(args.config)
    else:
        data = vars(args)
        results = [run_case(case_from_mapping(data))]
    for result in results:
        print(f"{result['case_name']}: a={result['a']:.12g}, b={result['b']:.12g}")


if __name__ == "__main__":
    main()
