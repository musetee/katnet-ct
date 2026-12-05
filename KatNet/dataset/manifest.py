from __future__ import annotations
import pdb

"""
Pandas/Parquet manifest generator and loader for Mayo LDCT datasets.

Generates a portable table with one row per patient/dose/slice thickness/kernel.
Paths are stored relative to a data root supplied when the manifest is loaded.

Usage:
    python -m KatNet.dataset.manifest --data-root data\mayo --output-dir processed_mayo
    python -m KatNet.dataset.manifest --config configs\dataset_manifest.yaml

CSV-driven scan manifest loader.

This module does not load projection or image data. It only resolves and
returns scan paths and case metadata so downstream code can decide what to
load later.

"""
add_geometry_info = False
GEOMETRY_MANIFEST_COLUMNS = [
    "patient_id", "dose", "proj_path", "img_path", "recon_path", "recon_method",
    "slice_thickness", "detector", "manufacturer", "manufacturer_model_name",
    "kvp", "xray_tube_current", "rotation_direction", "revolution_time", "exposure_time",
    "reconstruction_diameter", "table_feed_per_rotation", "pitch_factor",
    "ctdivol", "pitch_positive", "valid", "kernel",
]
FLOAT_MANIFEST_COLUMNS = (
    "kvp",
    "xray_tube_current",
    "revolution_time",
    "reconstruction_diameter",
    "table_feed_per_rotation",
    "pitch_factor",
    "ctdivol",
    "exposure_time",
)
BASE_MANIFEST_COLUMNS = [
    "patient_id", "dose", "manufacturer", "slice_thickness", "kernel", "proj_path",
    "img_path", "recon_path", "recon_method"
]
MANIFEST_COLUMNS = BASE_MANIFEST_COLUMNS


import argparse
import csv
import logging
import math
import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import yaml
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


def _round_significant(
    value: Any,
    digits: int = 4,
    *,
    absolute: bool = False,
) -> float | str:
    """Return a finite numeric value rounded to the requested significant digits."""
    if value is None or str(value).strip() == "":
        return ""
    number = float(value)
    if not math.isfinite(number):
        return ""
    if absolute:
        number = abs(number)
    return float(f"{number:.{digits}g}")


def _read_dicom_geometry(
    proj_folder: str,
    img_folder: str | None,
) -> Dict[str, Any]:
    """Read geometry metadata only when the manifest requests it."""
    from KatNet.dataset.read_img import read_dicom_img
    from KatNet.dataset.read_proj import read_dicom

    _, proj_parser = read_dicom(0, 5, proj_folder, verbose=False)
    img_parser = None
    if img_folder:
        _, img_parser = read_dicom_img(0, 5, img_folder)
    image_pitch_factor = (
        getattr(img_parser, "pitch_factor_read_from_img_parser", None)
        if img_parser is not None
        else None
    )
    projection_pitch_factor = getattr(
        proj_parser, "pitch_factor_read_from_proj_parser", None
    )
    pitch_factor = (
        image_pitch_factor
        if image_pitch_factor is not None
        else projection_pitch_factor
    )
    raw_pitch = getattr(proj_parser, "pitch", None)
    pitch = (
        float(raw_pitch)
        if raw_pitch is not None and str(raw_pitch).strip()
        else None
    )
    table_feed_per_rotation = (
        getattr(img_parser, "table_feed_per_rotation", None)
        if img_parser is not None
        else None
    )
    return {
        "manufacturer": str(getattr(proj_parser, "Manufacturer", "Unknown")),
        "manufacturer_model_name": (
            str(getattr(img_parser, "manufacturer_model_name", "") or "")
            if img_parser is not None
            else ""
        ),
        "kvp": _round_significant(
            getattr(img_parser, "kVp", None)
            if img_parser is not None
            else None
        ),
        "xray_tube_current": _round_significant(
            getattr(img_parser, "xray_tube_current", None)
            if img_parser is not None
            else None
        ),
        "rotation_direction": (
            str(getattr(img_parser, "rotation_direction", "") or "")
            if img_parser is not None
            else ""
        ),
        "revolution_time": _round_significant(
            getattr(img_parser, "revolution_time", None)
            if img_parser is not None
            else None
        ),
        "exposure_time": _round_significant(
            getattr(img_parser, "exposure_time", None)
            if img_parser is not None
            else None
        ),
        "reconstruction_diameter": _round_significant(
            getattr(img_parser, "reconstruction_diameter", None)
            if img_parser is not None
            else None
        ),
        "table_feed_per_rotation": _round_significant(
            table_feed_per_rotation,
            absolute=True,
        ),
        "pitch_factor": _round_significant(pitch_factor),
        "ctdivol": _round_significant(
            getattr(img_parser, "ctdivol", None)
            if img_parser is not None
            else None
        ),
        "pitch_positive": "" if pitch is None else pitch > 0,
        "kernel": (
            getattr(img_parser, "kernel", "") or ""
            if img_parser is not None
            else ""
        ),
        "slice_thickness": (
            str(getattr(img_parser, "Slice_Thickness", "") or "")
            if img_parser is not None
            else ""
        ),
    }

def _configure_logging(
    log_level: str,
    log_file: str | Path | None = None,
) -> Path | None:
    """Configure console logging and an optional fresh manifest log file."""
    level = getattr(logging, str(log_level).upper())
    log_format = "%(asctime)s [%(levelname)s] %(message)s"
    formatter = logging.Formatter(log_format)
    logging.basicConfig(level=level, format=log_format)
    logger.setLevel(level)

    # ``main`` can be called more than once by tests or an interactive session.
    # Replace only the file handler installed by this module, while preserving
    # unrelated application handlers.
    for handler in list(logger.handlers):
        if getattr(handler, "_dataset_manifest_file_handler", False):
            logger.removeHandler(handler)
            handler.close()

    if log_file is None:
        return None
    log_path = Path(log_file).expanduser()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(
        log_path, mode="w", encoding="utf-8"
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    file_handler._dataset_manifest_file_handler = True
    logger.addHandler(file_handler)
    return log_path




def _manifest_path(
    path: str,
    data_root: str,
    *,
    use_relative_path: bool,
) -> str:
    """Return either a portable root-relative path or an absolute path."""
    if not path:
        return ""
    if not use_relative_path:
        return str(Path(path).expanduser().resolve())
    try:
        relative = os.path.relpath(os.path.abspath(path), os.path.abspath(data_root))
    except ValueError as exc:
        raise ValueError(f"Path {path!r} is not under the same root as {data_root!r}") from exc
    if relative == os.pardir or relative.startswith(os.pardir + os.sep):
        raise ValueError(f"Manifest path must be below data root: {path}")
    return Path(relative).as_posix()


@dataclass(frozen=True)
class ScanManifestRow:
    """One scan entry from a CSV manifest."""

    data_root: str
    patient: str
    dose: str
    case_name: str
    slice_thickness: Optional[str] = None
    kernel: Optional[str] = None
    recon_method: Optional[str] = None
    manufacturer: Optional[str] = None
    manufacturer_model_name: Optional[str] = None
    kvp: Optional[str] = None
    xray_tube_current: Optional[str] = None
    rotation_direction: Optional[str] = None
    revolution_time: Optional[str] = None
    exposure_time: Optional[str] = None
    reconstruction_diameter: Optional[str] = None
    pitch: Optional[str] = None
    pitch_factor: Optional[str] = None
    ctdivol: Optional[str] = None
    proj_folder: Optional[str] = None
    img_folder: Optional[str] = None
    proj_folder_fd: Optional[str] = None
    proj_folder_ld: Optional[str] = None
    img_folder_fd: Optional[str] = None
    img_folder_ld: Optional[str] = None
    patient_root: Optional[str] = None
    pitch_positive: Optional[str] = None


def _row_value(row: Mapping[str, Any], *names: str) -> Optional[str]:
    for name in names:
        value = row.get(name)
        if value is None:
            continue
        text = str(value).strip()
        if text and text.lower() not in {"nan", "none", "null"}:
            return text
    return None


def _normalize_row(row: Mapping[str, Any], row_index: int) -> ScanManifestRow:
    """Normalize either the legacy or current portable manifest schema."""
    data_root = _row_value(row, "data_root", "root") or ""
    patient = _row_value(row, "patient", "patient_id") or ""
    dose = (_row_value(row, "dose") or "").lower()
    slice_thickness = _row_value(row, "slice_thickness")
    kernel = _row_value(row, "kernel")
    recon_method = _row_value(row, "recon_method", "method")
    manufacturer = _row_value(row, "manufacturer")
    case_name = (
        _row_value(row, "case_name", "case", "case_id")
        or "_".join(
            part for part in (
                patient, dose, slice_thickness, kernel, recon_method
            )
            if part
        )
    )
    portable_schema = any(
        name in row for name in ("patient_id", "case_id", "proj_path", "img_path")
    )

    # Portable manifests intentionally omit an absolute data root. Consumers
    # such as image-domain inference only need their patient IDs and provide a
    # separate reconstruction --data-root on the command line.
    if not data_root and not portable_schema:
        raise ValueError(f"Row {row_index}: missing data_root/root")
    if not patient:
        raise ValueError(f"Row {row_index}: missing patient/patient_id")
    if dose not in {"fd", "ld"}:
        raise ValueError(f"Row {row_index}: dose must be 'fd' or 'ld', got {dose!r}")

    return ScanManifestRow(
        data_root=data_root,
        patient=patient,
        dose=dose,
        slice_thickness=slice_thickness,
        kernel=kernel,
        recon_method=recon_method,
        manufacturer=manufacturer,
        manufacturer_model_name=_row_value(row, "manufacturer_model_name"),
        kvp=_row_value(row, "kvp", "kVp"),
        xray_tube_current=_row_value(row, "xray_tube_current"),
        rotation_direction=_row_value(row, "rotation_direction"),
        revolution_time=_row_value(row, "revolution_time"),
        exposure_time=_row_value(row, "exposure_time"),
        reconstruction_diameter=_row_value(row, "reconstruction_diameter"),
        pitch=_row_value(row, "table_feed_per_rotation"),
        pitch_factor=_row_value(row, "pitch_factor"),
        ctdivol=_row_value(row, "ctdivol"),
        case_name=case_name,
        patient_root=_row_value(row, "patient_root"),
        proj_folder=_row_value(row, "proj_folder", "proj_path"),
        img_folder=_row_value(row, "img_folder", "img_path"),
        proj_folder_fd=_row_value(row, "proj_folder_fd", "proj_fd"),
        proj_folder_ld=_row_value(row, "proj_folder_ld", "proj_ld"),
        img_folder_fd=_row_value(row, "img_folder_fd", "img_fd"),
        img_folder_ld=_row_value(row, "img_folder_ld", "img_ld"),
        pitch_positive=_row_value(row, "pitch_positive"),
    )


def load_scan_manifest_csv(
    csv_path: str | Path | Sequence[Mapping[str, Any]],
    data_root: str | Path | None = None,
) -> list[ScanManifestRow]:
    """Load legacy or portable scan rows from CSV/Parquet.

    Folder columns are read directly; aliases such as ``proj_fd`` and
    ``img_ld`` are accepted for ``proj_folder_fd`` and ``img_folder_ld``. The
    current portable aliases ``patient_id``, ``case_id``, ``proj_path``, and
    ``img_path`` are also accepted.
    """

    if isinstance(csv_path, Sequence) and not isinstance(csv_path, (str, bytes, Path)):
        rows = []
        for row_index, original in enumerate(csv_path, start=1):
            if not isinstance(original, Mapping):
                raise ValueError(f"Inline dataset row {row_index} must be a mapping")
            row = dict(original)
            if not _row_value(row, "data_root", "root"):
                # Patient-only inline rows are useful as filters for prepared
                # image datasets and do not need scan paths of their own.
                row["data_root"] = str(data_root) if data_root is not None else "."
            row.setdefault("dose", "ld")
            rows.append(_normalize_row(row, row_index))
        return rows

    csv_path = Path(csv_path)
    if csv_path.suffix.lower() in {".parquet", ".pq"}:
        import pandas as pd

        records = pd.read_parquet(csv_path).to_dict("records")
        return [
            _normalize_row(row, row_index)
            for row_index, row in enumerate(records, start=1)
        ]
    if csv_path.suffix.lower() != ".csv":
        raise ValueError("Scan manifest must use .csv, .parquet, or .pq")
    rows: list[ScanManifestRow] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row_index, row in enumerate(reader, start=1):
            rows.append(_normalize_row(row, row_index))
    return rows


def load_manifest_dataframe(
    manifest_path: str | Path,
    query: Optional[str] = None,
):
    """Load a Parquet/CSV manifest and optionally filter it with DataFrame.query."""
    import pandas as pd

    manifest_path = Path(manifest_path)
    suffix = manifest_path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        dataframe = pd.read_parquet(manifest_path)
    elif suffix == ".csv":
        dataframe = pd.read_csv(manifest_path)
    else:
        raise ValueError("Manifest must use .parquet, .pq, or .csv")
    required_columns = {"patient_id", "dose"}
    missing_required = required_columns - set(dataframe.columns)
    if missing_required:
        raise ValueError(
            "Manifest is missing columns: "
            + ", ".join(sorted(missing_required))
        )

    # Reconstruction metadata was added when reconstruction results changed
    # from extra rows to columns on the matching acquisition row.
    if "recon_path" not in dataframe.columns:
        dataframe["recon_path"] = ""
    if "recon_method" not in dataframe.columns:
        dataframe["recon_method"] = ""
    for column in MANIFEST_COLUMNS:
        if column not in dataframe.columns:
            dataframe[column] = ""
    if query:
        dataframe = dataframe.query(query)
    return dataframe.reset_index(drop=True)


class ScanManifestDataset(Dataset):
    """Dataset backed by a portable table or a legacy paired-scan CSV.

    Each item returns metadata only; no image or projection arrays are loaded.
    """

    def __init__(
        self,
        manifest_path: str | Path | Sequence[Mapping[str, Any]],
        data_root: str | Path | None = None,
        query: Optional[str] = None,
    ):
        self.data_root = Path(data_root).expanduser() if data_root is not None else None
        self.legacy_rows: list[ScanManifestRow] | None = None
        if isinstance(manifest_path, Sequence) and not isinstance(
            manifest_path, (str, bytes, Path)
        ):
            self.manifest_path = None
            self.legacy_rows = load_scan_manifest_csv(
                manifest_path, data_root=self.data_root
            )
            self.dataframe = None
            return
        self.manifest_path = Path(manifest_path)
        try:
            self.dataframe = load_manifest_dataframe(self.manifest_path, query=query)
        except ValueError:
            if self.manifest_path.suffix.lower() != ".csv":
                raise
            if query:
                raise ValueError("query is not supported for legacy CSV manifests")
            self.legacy_rows = load_scan_manifest_csv(self.manifest_path)
            self.dataframe = None
        if self.dataframe is not None and self.data_root is None:
            path_values = [
                str(value).strip()
                for column in ("proj_path", "img_path", "recon_path")
                for value in self.dataframe[column].fillna("")
                if str(value).strip()
            ]
            if any(not Path(value).expanduser().is_absolute() for value in path_values):
                raise ValueError(
                    "Manifest contains relative proj_path/img_path values; "
                    "pass data_root to ScanManifestDataset/make_scan_manifest_loader"
                )

    def __len__(self) -> int:
        return len(self.legacy_rows) if self.legacy_rows is not None else len(self.dataframe)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        import pandas as pd

        if self.legacy_rows is not None:
            row = self.legacy_rows[idx]
            root = Path(row.data_root).expanduser()

            def resolve(value: Optional[str]) -> str:
                if not value:
                    return ""
                path = Path(value).expanduser()
                return str(path if path.is_absolute() else root / path)

            return {
                **asdict(row),
                "proj_folder": resolve(row.proj_folder),
                "img_folder": resolve(row.img_folder),
                "proj_folder_fd": resolve(row.proj_folder_fd),
                "proj_folder_ld": resolve(row.proj_folder_ld),
                "img_folder_fd": resolve(row.img_folder_fd),
                "img_folder_ld": resolve(row.img_folder_ld),
                "patient_root": resolve(row.patient_root),
            }

        row = self.dataframe.iloc[idx].to_dict()
        item = {key: ("" if pd.isna(value) else value) for key, value in row.items()}
        proj_value = str(item["proj_path"]).strip()
        img_value = str(item["img_path"]).strip()
        recon_value = str(item["recon_path"]).strip()
        def resolve_portable_path(value: str) -> str:
            if not value:
                return ""
            path = Path(value).expanduser()
            if path.is_absolute():
                return str(path)
            if ".." in path.parts:
                raise ValueError(
                    f"Manifest row {idx + 1} contains an escaping path: {value}"
                )
            if self.data_root is None:
                raise ValueError(
                    "Relative manifest paths require data_root"
                )
            return str(self.data_root / path)

        item["proj_folder"] = resolve_portable_path(proj_value)
        item["img_folder"] = resolve_portable_path(img_value)
        item["recon_folder"] = resolve_portable_path(recon_value)
        # Compatibility aliases used by existing reconstruction scripts.
        thickness = str(item.get("slice_thickness", "")).strip()
        kernel = str(item.get("kernel", "")).strip()
        recon_method = str(item.get("recon_method", "")).strip()
        item["case_name"] = "_".join(
            part for part in (
                str(item["patient_id"]), str(item["dose"]), thickness, kernel,
                recon_method,
            )
            if part
        )
        item["patient"] = str(item["patient_id"])
        item["data_root"] = str(self.data_root)
        return item


def scan_manifest_collate(batch: list[Dict[str, Any]]) -> Dict[str, Any]:
    if not batch:
        return {}
    return {key: [item[key] for item in batch] for key in batch[0]}


def make_scan_manifest_loader(
    manifest_path: str | Path | Sequence[Mapping[str, Any]],
    data_root: str | Path | None = None,
    batch_size: int = 1,
    shuffle: bool = False,
    num_workers: int = 0,
    query: Optional[str] = None,
) -> DataLoader:
    """Build a loader for portable tables or self-rooted legacy CSV files."""

    dataset = ScanManifestDataset(manifest_path, data_root=data_root, query=query)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=scan_manifest_collate,
    )


def manifest_rows_to_dicts(rows: Sequence[ScanManifestRow]) -> list[Dict[str, Any]]:
    return [asdict(row) for row in rows]

# ---------------------------------------------------------------------------
# Mayo dataset
# ---------------------------------------------------------------------------

def _find_mayo_subfolders(patient_root: str) -> dict[str, str | None]:
    found = {"proj_ld": None, "proj_fd": None, "img_ld": None, "img_fd": None}
    for root, dirs, _ in os.walk(patient_root):
        for name in dirs:
            folder = os.path.join(root, name)
            upper = name.upper()
            if "PROJECTION" in upper:
                if "LOW" in upper and "DOSE" in upper and found["proj_ld"] is None:
                    found["proj_ld"] = folder
                if "FULL" in upper and "DOSE" in upper and found["proj_fd"] is None:
                    found["proj_fd"] = folder
            if "IMAGE" in upper:
                if "LOW" in upper and "DOSE" in upper and found["img_ld"] is None:
                    found["img_ld"] = folder
                if "FULL" in upper and "DOSE" in upper and found["img_fd"] is None:
                    found["img_fd"] = folder
    return found

def scan_mayo_dataset(data_root: str) -> List[str]:
    """
    Scan Mayo dataset directory and extract patient IDs.

    Parameters
    ----------
    data_root : str
        Root path to Mayo dataset

    Returns
    -------
    patient_ids : List[str]
        Sorted list of patient IDs found (e.g., ["c002", "c004", ...])
    """

    if not os.path.isdir(data_root):
        raise FileNotFoundError(f"Data root not found: {data_root}")

    patient_ids = []
    for entry in os.listdir(data_root):
        full_path = os.path.join(data_root, entry)
        if os.path.isdir(full_path):
            # Check if this looks like a patient folder (typically contains projection/image subfolders)
            found = _find_mayo_subfolders(full_path)
            if found["proj_fd"] or found["proj_ld"]:
                patient_ids.append(entry.upper())

    patient_ids.sort()
    return patient_ids

def generate_mayo_manifest_for_patient(
    data_root: str,
    patient_id: str,
    dose: str = "fd",
    output_csv: Optional[Path] = None,
    use_relative_path: bool = True,
) -> List[Dict]:
    patient_root = os.path.join(data_root, str(patient_id).strip().upper())
    if not os.path.isdir(patient_root):
        raise FileNotFoundError(f"Patient folder not found: {patient_root}")

    # Locate data folders
    found = _find_mayo_subfolders(patient_root)
    proj_folder_fd = found.get("proj_fd") or ""
    proj_folder_ld = found.get("proj_ld") or ""
    img_folder_fd = found.get("img_fd") or ""
    img_folder_ld = found.get("img_ld") or ""
    proj_folder = proj_folder_fd if dose == "fd" else proj_folder_ld
    img_folder = img_folder_fd if dose == "fd" else img_folder_ld
    if not proj_folder:
        raise FileNotFoundError(f"Could not find projection folder for {dose} dose under {patient_root}")
    if not img_folder:
        logger.warning(
            "Patient %s (%s) has projections but no matching image folder; "
            "keeping the manifest row with an empty img_path",
            patient_id, dose,
        )

    geometry = _read_dicom_geometry(proj_folder, img_folder) if add_geometry_info else {}
    if add_geometry_info:
        logger.info(
            "Patient %s (%s): manufacturer=%s, pitch_positive=%s",
            patient_id, dose, geometry["manufacturer"], geometry["pitch_positive"],
        )
    else:
        logger.info("Patient %s (%s): folders resolved; geometry skipped", patient_id, dose)

    return [
        {
            "patient_id": patient_id.upper(),
            "detector": "EID",
            "manufacturer": geometry.get("manufacturer", ""),
            "manufacturer_model_name": geometry.get("manufacturer_model_name", ""),
            "kvp": geometry.get("kvp", ""),
            "xray_tube_current": geometry.get("xray_tube_current", ""),
            "rotation_direction": geometry.get("rotation_direction", ""),
            "revolution_time": geometry.get("revolution_time", ""),
            "exposure_time": geometry.get("exposure_time", ""),
            "reconstruction_diameter": geometry.get("reconstruction_diameter", ""),
            "dose": dose,
            "table_feed_per_rotation": geometry.get("table_feed_per_rotation", ""),
            "pitch_factor": geometry.get("pitch_factor", ""),
            "ctdivol": geometry.get("ctdivol", ""),
            "pitch_positive": geometry.get("pitch_positive", ""),
            "recon_path": "",
            "recon_method": "",
            "kernel": geometry.get("kernel", ""),
            "slice_thickness": geometry.get("slice_thickness", ""),
            "proj_path": _manifest_path(
                proj_folder, data_root, use_relative_path=use_relative_path
            ),
            "img_path": _manifest_path(
                img_folder, data_root, use_relative_path=use_relative_path
            ),
            "split": "",
            "valid": True,
            "notes": "",
        }
    ]

# ---------------------------------------------------------------------------
# Mayo Challenge dataset (separate proj/img roots, QD = quarter dose = LD)
# ---------------------------------------------------------------------------

_CHALLENGE_PROJ_SUBDIR = "Training_Projection_Data"
_CHALLENGE_IMG_SUBDIR = "Training_Image_Data"
_CHALLENGE_TEST_PROJ_SUBDIR = "Testing_Projection_Data"
_CHALLENGE_TEST_IMG_SUBDIR = "Testing_Image_Data"


def _find_mayo_challenge_subfolders(
    data_root: str | Path,
    patient: str,
    split: str = "train",
    slice_thickness: str = "1mm",
    kernel: str = "B30",
) -> Dict[str, Optional[str]]:
    """Resolve FD/LD projection and image folders for one Mayo Challenge patient.

    Expected layout under *data_root* (training)::

        Training_Projection_Data/<patient>/DICOM-CT-PD_FD   <- fd proj
        Training_Projection_Data/<patient>/DICOM-CT-PD_QD   <- ld proj
        Training_Image_Data/1mm B30/full_1mm/<patient>/full_1mm
        Training_Image_Data/1mm D45/full_1mm_sharp/<patient>/full_1mm_sharp

    For testing, substitute ``Testing_Projection_Data`` / ``Testing_Image_Data``.
    The image kernel directory is selected explicitly (for example,
    ``1mm B30`` or ``1mm D45``).
    """
    root = Path(data_root)
    patient = patient.strip().upper()

    proj_subdir = _CHALLENGE_PROJ_SUBDIR if split == "train" else _CHALLENGE_TEST_PROJ_SUBDIR
    img_subdir = _CHALLENGE_IMG_SUBDIR if split == "train" else _CHALLENGE_TEST_IMG_SUBDIR

    proj_base = root / proj_subdir / patient
    proj_fd = str(proj_base / "DICOM-CT-PD_FD") if (proj_base / "DICOM-CT-PD_FD").is_dir() else None
    proj_ld = str(proj_base / "DICOM-CT-PD_QD") if (proj_base / "DICOM-CT-PD_QD").is_dir() else None

    img_root = root / img_subdir
    img_fd: Optional[str] = None
    img_ld: Optional[str] = None
    kernel_label = str(kernel).strip().upper()
    kernel_dir = img_root / f"{slice_thickness} {kernel_label}"
    if kernel_dir.is_dir():
        suffix = "_sharp" if kernel_label == "D45" else ""
        fd_series = f"full_{slice_thickness}{suffix}"
        ld_series = f"quarter_{slice_thickness}{suffix}"
        fd_candidate = kernel_dir / fd_series / patient / fd_series if split == "train" else kernel_dir / patient / fd_series
        ld_candidate = kernel_dir / ld_series / patient / ld_series if split == "train" else kernel_dir / patient / ld_series
        if fd_candidate.is_dir():
            img_fd = str(fd_candidate)
        if ld_candidate.is_dir():
            img_ld = str(ld_candidate)

    return {"proj_fd": proj_fd, "proj_ld": proj_ld, "img_fd": img_fd, "img_ld": img_ld}


def _count_dicom_files(folder: Optional[str]) -> int:
    """Count DICOM files directly inside a resolved dataset folder."""
    if not folder:
        return 0

    path = Path(folder)
    if not path.is_dir():
        return 0

    return sum(
        1
        for entry in path.iterdir()
        if entry.is_file() and entry.suffix.lower() == ".dcm"
    )


def log_dicom_file_counts(
    patient_ids: List[str],
    folder_resolver: Callable[[str], Dict[str, Optional[str]]],
    output_path: Optional[Path] = None,
) -> List[Dict]:
    """Log and optionally save per-patient FD/LD projection and image counts."""
    count_keys = ("proj_fd", "proj_ld", "img_fd", "img_ld")
    totals = {key: 0 for key in count_keys}
    flagged_patients = []
    summary_rows = []

    logger.info("=" * 86)
    logger.info("Dataset DICOM File Count Summary")
    logger.info("=" * 86)
    logger.info(
        "%-12s %10s %10s %10s %10s  %s",
        "Patient",
        "FD proj",
        "LD proj",
        "FD image",
        "LD image",
        "Check",
    )
    logger.info("-" * 86)

    total_patients = len(patient_ids)
    for patient_index, patient_id in enumerate(patient_ids, start=1):
        print(
            f"[count {patient_index}/{total_patients}] Checking DICOM files: {patient_id}",
            flush=True,
        )
        found = folder_resolver(patient_id)
        counts = {key: _count_dicom_files(found.get(key)) for key in count_keys}
        for key in count_keys:
            totals[key] += counts[key]

        checks = []
        missing = [key for key in count_keys if counts[key] == 0]
        if missing:
            checks.append("missing: " + ",".join(missing))
        if counts["proj_fd"] != counts["proj_ld"]:
            checks.append("projection mismatch")
        if counts["img_fd"] != counts["img_ld"]:
            checks.append("image mismatch")

        check_text = "; ".join(checks) if checks else "OK"
        if checks:
            flagged_patients.append(patient_id)

        summary_rows.append(
            {
                "patient": patient_id,
                "proj_fd_count": counts["proj_fd"],
                "proj_ld_count": counts["proj_ld"],
                "proj_fd_minus_ld": counts["proj_fd"] - counts["proj_ld"],
                "img_fd_count": counts["img_fd"],
                "img_ld_count": counts["img_ld"],
                "img_fd_minus_ld": counts["img_fd"] - counts["img_ld"],
                "status": check_text,
                "proj_fd_folder": found.get("proj_fd") or "",
                "proj_ld_folder": found.get("proj_ld") or "",
                "img_fd_folder": found.get("img_fd") or "",
                "img_ld_folder": found.get("img_ld") or "",
            }
        )

        logger.info(
            "%-12s %10d %10d %10d %10d  %s",
            patient_id,
            counts["proj_fd"],
            counts["proj_ld"],
            counts["img_fd"],
            counts["img_ld"],
            check_text,
        )
        print(
            f"[count {patient_index}/{total_patients}] Completed: {patient_id} ({check_text})",
            flush=True,
        )

    logger.info("-" * 86)
    logger.info(
        "%-12s %10d %10d %10d %10d",
        "TOTAL",
        totals["proj_fd"],
        totals["proj_ld"],
        totals["img_fd"],
        totals["img_ld"],
    )
    if flagged_patients:
        logger.warning(
            "Patients with missing or unmatched DICOM counts (%d): %s",
            len(flagged_patients),
            ", ".join(flagged_patients),
        )
    else:
        logger.info("All patient FD/LD DICOM counts match and are non-zero.")
    logger.info("=" * 86)

    if output_path is not None:
        total_checks = []
        if totals["proj_fd"] != totals["proj_ld"]:
            total_checks.append("projection mismatch")
        if totals["img_fd"] != totals["img_ld"]:
            total_checks.append("image mismatch")
        summary_rows.append(
            {
                "patient": "TOTAL",
                "proj_fd_count": totals["proj_fd"],
                "proj_ld_count": totals["proj_ld"],
                "proj_fd_minus_ld": totals["proj_fd"] - totals["proj_ld"],
                "img_fd_count": totals["img_fd"],
                "img_ld_count": totals["img_ld"],
                "img_fd_minus_ld": totals["img_fd"] - totals["img_ld"],
                "status": "; ".join(total_checks) if total_checks else "OK",
                "proj_fd_folder": "",
                "proj_ld_folder": "",
                "img_fd_folder": "",
                "img_ld_folder": "",
            }
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        logger.info("Wrote DICOM file count summary to %s", output_path)

    return summary_rows


def _default_count_summary_name(manifest_name: str) -> str:
    """Build the companion count-summary filename from the manifest filename."""
    manifest_path = Path(manifest_name)
    return f"{manifest_path.stem}_dicom_counts.csv"

def write_manifest_table(
    entries: List[Dict],
    output_path: Path,
    csv_output_path: Optional[Path] = None,
) -> None:
    """Write the canonical manifest as Parquet and optionally as CSV."""
    if not entries:
        logger.warning(f"No entries to write to {output_path}")
        return

    import pandas as pd

    columns = (
        GEOMETRY_MANIFEST_COLUMNS if add_geometry_info else MANIFEST_COLUMNS
    )
    dataframe = pd.DataFrame(entries, columns=columns)
    # Slice thickness is categorical manifest metadata rather than a uniformly
    # numeric column: regular Mayo rows may contain DICOM numbers, missing-image
    # rows are empty, and Challenge rows use labels such as ``1mm``/``3mm``.
    # Normalizing it to text prevents PyArrow from inferring ``double`` and then
    # failing when it encounters an empty string.
    if "slice_thickness" in dataframe.columns:
        dataframe["slice_thickness"] = dataframe["slice_thickness"].map(
            lambda value: "" if pd.isna(value) else str(value)
        )
    for column in FLOAT_MANIFEST_COLUMNS:
        if column not in dataframe.columns:
            continue
        numeric = pd.to_numeric(dataframe[column], errors="coerce")
        dataframe[column] = numeric.map(
            lambda value: (
                _round_significant(value)
                if pd.notna(value)
                else float("nan")
            )
        )
    duplicate_key = [
        "patient_id", "dose", "slice_thickness", "kernel", "recon_method"
    ]
    duplicate_mask = dataframe.duplicated(subset=duplicate_key)
    if duplicate_mask.any():
        duplicates = dataframe.loc[duplicate_mask, duplicate_key].to_dict(
            "records"
        )
        raise ValueError(
            "Duplicate patient_id/dose/slice_thickness/kernel rows: "
            f"{duplicates}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        dataframe.to_parquet(output_path, index=False)
    except ImportError as exc:
        raise RuntimeError(
            "Writing Parquet requires pyarrow. Install/update the project environment first."
        ) from exc
    logger.info("Wrote %d entries to %s", len(dataframe), output_path)
    if csv_output_path is not None:
        csv_output_path.parent.mkdir(parents=True, exist_ok=True)
        dataframe.to_csv(
            csv_output_path,
            index=False,
            float_format="%.4g",
        )
        logger.info("Wrote inspectable CSV to %s", csv_output_path)


def add_reconstruction_paths(
    source_dataframe,
    reconstruction_root: str | Path,
    data_root: str | Path,
    *,
    method: str = "katsevich",
    filter_name: str = "none",
    use_relative_path: bool = True,
):
    """Add each reconstruction folder to its existing patient/dose row."""
    del filter_name  # Retained as CLI-compatible, currently informational only.

    method = str(method).strip().lower()
    if not method:
        raise ValueError("Reconstruction method must not be empty")

    reconstruction_root = Path(reconstruction_root)
    if not reconstruction_root.is_dir():
        raise FileNotFoundError(f"Reconstruction root does not exist: {reconstruction_root}")

    candidates: list[tuple[str, str, str, Path]] = []
    for patient_dir in sorted(path for path in reconstruction_root.iterdir() if path.is_dir()):
        patient_id = patient_dir.name.strip().upper()
        for dose in ("fd", "ld"):
            image_dir = patient_dir / dose
            if image_dir.is_dir():
                candidates.append((patient_id, dose, "", image_dir))
        for image_dir in sorted(
            path for path in patient_dir.iterdir() if path.is_dir()
        ):
            match = re.fullmatch(
                r"(full|quarter)_(1mm|3mm)", image_dir.name.casefold()
            )
            if match:
                dose = "fd" if match.group(1) == "full" else "ld"
                candidates.append(
                    (patient_id, dose, match.group(2), image_dir)
                )

    dataframe = source_dataframe.copy()
    if "recon_path" not in dataframe.columns:
        dataframe["recon_path"] = ""
    if "recon_method" not in dataframe.columns:
        dataframe["recon_method"] = ""
    dataframe["recon_method"] = method
    if "slice_thickness" not in dataframe.columns:
        dataframe["slice_thickness"] = ""
    dataframe["slice_thickness"] = dataframe["slice_thickness"].fillna("")
    if "kernel" not in dataframe.columns:
        dataframe["kernel"] = ""
    dataframe["kernel"] = dataframe["kernel"].fillna("")
    duplicate_key = ["patient_id", "dose", "slice_thickness", "kernel"]
    duplicate_mask = dataframe.duplicated(subset=duplicate_key, keep=False)
    if duplicate_mask.any():
        duplicates = dataframe.loc[
            duplicate_mask, duplicate_key
        ].drop_duplicates().to_dict("records")
        raise ValueError(
            "Source manifest must contain one row per "
            "patient_id/dose/slice_thickness/kernel; "
            f"duplicates: {duplicates}"
        )

    print(f"Found {len(candidates)} reconstruction folder(s)", flush=True)
    matched_count = 0
    matched_folder_count = 0
    for index, (patient_id, dose, slice_thickness, image_dir) in enumerate(
        candidates, start=1
    ):
        case_label = "_".join(
            part for part in (patient_id, dose, slice_thickness) if part
        )
        print(f"[{index}/{len(candidates)}] Matching: {case_label}", flush=True)

        match_mask = (
            (dataframe["patient_id"].astype(str).str.upper() == patient_id)
            & (dataframe["dose"].astype(str).str.lower() == dose)
        )
        if slice_thickness:
            match_mask &= (
                dataframe["slice_thickness"].astype(str).str.lower()
                == slice_thickness
            )
        matches = dataframe.index[match_mask]
        if len(matches) == 0:
            logger.warning(
                "Skipping %s: no source manifest row for patient/dose", case_label
            )
            print(
                f"[{index}/{len(candidates)}] Skipped: {case_label}: no source row",
                flush=True,
            )
            continue
        dataframe.loc[matches, "recon_path"] = _manifest_path(
            str(image_dir), str(data_root),
            use_relative_path=use_relative_path,
        )
        dataframe.loc[matches, "recon_method"] = method
        matched_count += len(matches)
        matched_folder_count += 1
        print(f"[{index}/{len(candidates)}] Matched: {case_label}", flush=True)

    logger.info(
        "Matched %d of %d reconstruction folders; updated %d manifest rows",
        matched_folder_count, len(candidates), matched_count,
    )
    dataframe.attrs["matched_reconstruction_count"] = matched_count
    return dataframe


def _normalize_reconstruction_specs(
    reconstruction: object,
    *,
    method: str,
    reconstruction_root: str,
    filter_name: str,
) -> list[dict[str, str]]:
    """Normalize legacy single-method settings or a YAML reconstruction list."""
    if reconstruction is None:
        reconstruction = [{
            "method": method,
            "reconstruction_root": reconstruction_root,
            "filter_name": filter_name,
        }]
    if not isinstance(reconstruction, list) or not reconstruction:
        raise ValueError("manifest.reconstruction must be a non-empty YAML list")

    specs: list[dict[str, str]] = []
    seen_methods: set[str] = set()
    allowed = {"method", "reconstruction_root", "filter_name"}
    for index, raw_spec in enumerate(reconstruction, start=1):
        if not isinstance(raw_spec, Mapping):
            raise ValueError(f"manifest.reconstruction entry {index} must be a mapping")
        spec = {_normalize_config_key(key): value for key, value in raw_spec.items()}
        unknown = set(spec) - allowed
        if unknown:
            raise ValueError(
                f"Unknown setting(s) in manifest.reconstruction entry {index}: "
                + ", ".join(sorted(unknown))
            )
        normalized_method = str(spec.get("method", "recon")).strip().lower()
        root = str(spec.get("reconstruction_root", "")).strip()
        normalized_filter = str(spec.get("filter_name", "none")).strip().lower()
        if not normalized_method:
            raise ValueError(
                f"manifest.reconstruction entry {index} method must not be empty"
            )
        if normalized_method in seen_methods:
            raise ValueError(
                f"Duplicate reconstruction method: {normalized_method}"
            )
        if not root:
            raise ValueError(
                f"manifest.reconstruction entry {index} requires reconstruction_root"
            )
        seen_methods.add(normalized_method)
        specs.append({
            "method": normalized_method,
            "reconstruction_root": root,
            "filter_name": normalized_filter,
        })
    return specs


def add_multiple_reconstruction_paths(
    source_dataframe,
    reconstruction_specs: Sequence[Mapping[str, str]],
    data_root: str | Path,
    *,
    use_relative_path: bool = True,
):
    """Expand acquisition rows once per method and attach each recon path."""
    import pandas as pd

    base = source_dataframe.copy()
    for column in ("slice_thickness", "kernel"):
        if column not in base.columns:
            base[column] = ""
        base[column] = base[column].fillna("")
    base["recon_path"] = ""
    base["recon_method"] = ""
    acquisition_key = ["patient_id", "dose", "slice_thickness", "kernel"]
    base = base.drop_duplicates(subset=acquisition_key, keep="first").reset_index(
        drop=True
    )

    method_frames = []
    matched_count = 0
    for spec in reconstruction_specs:
        method_frame = add_reconstruction_paths(
            base,
            spec["reconstruction_root"],
            data_root,
            method=spec["method"],
            filter_name=spec.get("filter_name", "none"),
            use_relative_path=use_relative_path,
        )
        matched_count += int(
            method_frame.attrs.get("matched_reconstruction_count", 0)
        )
        method_frames.append(method_frame)
    combined = pd.concat(method_frames, ignore_index=True)
    combined.attrs["matched_reconstruction_count"] = matched_count
    return combined


# ---------------------------------------------------------------------------
# Mayo Challenge manifest creator
# ---------------------------------------------------------------------------

def scan_mayo_challenge_dataset(data_root: str, split: str = "train") -> List[str]:
    """Return sorted patient IDs found under the challenge projection root for the given split."""
    proj_subdir = _CHALLENGE_PROJ_SUBDIR if split == "train" else _CHALLENGE_TEST_PROJ_SUBDIR
    proj_root = os.path.join(data_root, proj_subdir)
    if not os.path.isdir(proj_root):
        raise FileNotFoundError(f"Projection root not found: {proj_root}")

    patient_ids = []
    for entry in os.listdir(proj_root):
        full_path = os.path.join(proj_root, entry)
        if os.path.isdir(full_path):
            found_1mm = _find_mayo_challenge_subfolders(data_root, entry, split=split, slice_thickness="1mm")
            if found_1mm["proj_fd"] or found_1mm["proj_ld"]:
                patient_ids.append(entry.upper())


    patient_ids.sort()
    return patient_ids


def generate_challenge_manifest_for_patient(
    data_root: str,
    patient_id: str,
    dose: str = "fd",
    split: str = "train",
    use_relative_path: bool = True,
    slice_thicknesses: Sequence[str] = ("1mm", "3mm"),
    kernels: Sequence[str] = ("B30", "D45"),
) -> List[Dict]:
    normalized_thicknesses = [
        str(value).strip().casefold() for value in slice_thicknesses
    ]
    if (
        not normalized_thicknesses
        or set(normalized_thicknesses) - {"1mm", "3mm"}
        or len(set(normalized_thicknesses)) != len(normalized_thicknesses)
    ):
        raise ValueError(
            "slice_thicknesses must contain unique values from: 1mm, 3mm"
        )
    normalized_kernels = [str(value).strip().upper() for value in kernels]
    if (
        not normalized_kernels
        or set(normalized_kernels) - {"B30", "D45"}
        or len(set(normalized_kernels)) != len(normalized_kernels)
    ):
        raise ValueError("kernels must contain unique values from: B30, D45")

    entries: list[Dict] = []
    for slice_thickness in normalized_thicknesses:
        for kernel in normalized_kernels:
            found = _find_mayo_challenge_subfolders(
                data_root,
                patient_id,
                split=split,
                slice_thickness=slice_thickness,
                kernel=kernel,
            )
            proj_folder = (
                found.get("proj_fd") if dose == "fd" else found.get("proj_ld")
            ) or ""
            img_folder = (
                found.get("img_fd") if dose == "fd" else found.get("img_ld")
            ) or ""
            if not proj_folder:
                raise FileNotFoundError(
                    f"Could not find {dose} projection folder for {patient_id} "
                    f"under {data_root}"
                )
            if not img_folder:
                logger.warning(
                    "Challenge %s patient %s (%s, %s, %s) has projections but "
                    "no matching image folder; keeping the row with an empty "
                    "img_path",
                    split, patient_id, dose, slice_thickness, kernel,
                )
            geometry = (
                _read_dicom_geometry(proj_folder, img_folder)
                if add_geometry_info else {}
            )
            if add_geometry_info:
                logger.info(
                    "Challenge %s patient %s (%s, %s, %s): manufacturer=%s, "
                    "pitch_positive=%s",
                    split, patient_id, dose, slice_thickness, kernel,
                    geometry["manufacturer"], geometry["pitch_positive"],
                )
            else:
                logger.info(
                    "Challenge %s patient %s (%s, %s, %s): folders resolved; "
                    "geometry skipped",
                    split, patient_id, dose, slice_thickness, kernel,
                )

            entries.append({
            "patient_id": patient_id.upper(),
            "detector": "EID",
            "manufacturer": geometry.get("manufacturer", ""),
            "manufacturer_model_name": geometry.get("manufacturer_model_name", ""),
            "kvp": geometry.get("kvp", ""),
            "xray_tube_current": geometry.get("xray_tube_current", ""),
            "rotation_direction": geometry.get("rotation_direction", ""),
            "revolution_time": geometry.get("revolution_time", ""),
            "exposure_time": geometry.get("exposure_time", ""),
            "reconstruction_diameter": geometry.get("reconstruction_diameter", ""),
            "dose": dose,
            "table_feed_per_rotation": geometry.get("table_feed_per_rotation", ""),
            "pitch_factor": geometry.get("pitch_factor", ""),
            "ctdivol": geometry.get("ctdivol", ""),
            "pitch_positive": geometry.get("pitch_positive", ""),
            "recon_path": "",
            "recon_method": "",
            "kernel": kernel,
            "slice_thickness": slice_thickness,
            "proj_path": _manifest_path(
                proj_folder, data_root, use_relative_path=use_relative_path
            ),
            "img_path": _manifest_path(
                img_folder, data_root, use_relative_path=use_relative_path
            ),
            "split": split,
            "valid": True,
            "notes": "",
            })
    return entries


def _normalize_config_key(value: object) -> str:
    return str(value).strip().replace("-", "_")


def _load_manifest_yaml(
    config_path: Path,
    parser: argparse.ArgumentParser,
) -> dict[str, Any]:
    """Load and validate manifest settings from a YAML mapping."""
    if not config_path.is_file():
        parser.error(f"YAML config does not exist: {config_path}")
    with config_path.open(encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)
    if not isinstance(loaded, Mapping):
        parser.error("Manifest YAML root must be a mapping")

    metadata_keys = {"description", "notes"}
    if "manifest" in loaded:
        unexpected_root = set(loaded) - metadata_keys - {"manifest"}
        if unexpected_root:
            parser.error(
                "When using a 'manifest' section, move these settings into it: "
                + ", ".join(sorted(map(str, unexpected_root)))
            )
        loaded = loaded["manifest"]
        if not isinstance(loaded, Mapping):
            parser.error("YAML 'manifest' must be a mapping")

    settings = {
        _normalize_config_key(key): value
        for key, value in loaded.items()
        if _normalize_config_key(key) not in metadata_keys
    }
    settings.pop("config", None)
    actions = {
        action.dest: action
        for action in parser._actions
        if action.dest not in {"help", "config"}
    }
    unknown = sorted(set(settings) - set(actions))
    if unknown:
        parser.error("Unknown YAML setting(s): " + ", ".join(unknown))

    converted: dict[str, Any] = {}
    for name, value in settings.items():
        action = actions[name]
        if isinstance(action, argparse.BooleanOptionalAction) or isinstance(
            action, (argparse._StoreTrueAction, argparse._StoreFalseAction)
        ):
            if not isinstance(value, bool):
                parser.error(f"YAML setting '{name}' must be true or false")
            converted[name] = value
            continue
        if name == "patients" and isinstance(value, list):
            value = ",".join(str(item) for item in value)
        if value is not None and action.type is not None:
            try:
                value = action.type(value)
            except (TypeError, ValueError) as error:
                parser.error(f"Invalid YAML value for '{name}': {error}")
        if action.choices is not None and value not in action.choices:
            parser.error(
                f"Invalid YAML value for '{name}': {value!r}; choose from "
                + ", ".join(map(str, action.choices))
            )
        converted[name] = value
    return converted


def _parse_manifest_args(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path, default=None)
    config_args, _ = config_parser.parse_known_args(argv)
    if config_args.config is not None:
        yaml_defaults = _load_manifest_yaml(
            config_args.config.expanduser(), parser
        )
        parser.set_defaults(**yaml_defaults)
    return parser.parse_args(argv)


def build_manifest_parser() -> argparse.ArgumentParser:
    """Build the CLI parser used as the schema for CLI and YAML settings."""
    parser = argparse.ArgumentParser(
        description="Generate a portable pandas/Parquet manifest for a Mayo LDCT dataset"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML file containing manifest-generation settings",
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        choices=("mayo", "challenge", "reconstruction"),
        default="mayo",
        help="Dataset layout; omit for the regular Mayo layout",
    )
    parser.add_argument(
        "--source-manifest",
        default=None,
        help="Existing Parquet/CSV table whose recon_path is updated",
    )
    parser.add_argument(
        "--reconstruction-root",
        default="outputs/recon/katsevich_recon",
        help="Folder containing <patient>/fd and <patient>/ld reconstruction folders",
    )
    parser.add_argument("--method", default="katsevich", help="Reconstruction method name")
    parser.add_argument("--filter-name", default="none", help="Reconstruction filter name")
    parser.add_argument(
        "--reconstruction",
        default=None,
        help=(
            "YAML-only list of reconstruction method/root/filter mappings; "
            "when omitted, the legacy single reconstruction settings are used"
        ),
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Dataset root (required for challenge; defaults to data/mayo for mayo)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory; default depends on the dataset layout",
    )
    parser.add_argument(
        "--patients",
        type=str,
        default=None,
        help="Comma-separated list of patient IDs to process. If None, scan all.",
    )
    parser.add_argument(
        "--doses",
        type=str,
        default="fd",
        choices=["fd", "ld", "both"],
        help="Dose level(s) to include",
    )
    parser.add_argument(
        "--output-manifest",
        type=str,
        default=None,
        help="Output Parquet filename; default depends on the dataset layout",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Inspectable CSV filename; defaults to the Parquet filename with .csv suffix",
    )
    parser.add_argument(
        "--skip-csv-export",
        action="store_true",
        help="Do not write the companion CSV inspection file",
    )
    parser.add_argument(
        "--output-counts",
        type=str,
        default=None,
        help=(
            "DICOM count summary filename. Defaults to "
            "<output-manifest stem>_dicom_counts.csv in --output-dir."
        ),
    )
    parser.add_argument(
        "--skip-count-summary",
        action="store_true",
        help="Skip the expensive per-folder DICOM file counting pass.",
    )
    parser.add_argument(
        "--use-relative-path",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Store proj_path/img_path relative to --data-root (default). "
            "Use --no-use-relative-path to store absolute paths."
        ),
    )
    parser.add_argument(
        "--add-geometry-info",
        action=argparse.BooleanOptionalAction,
        default=add_geometry_info,
        help=(
            "Read DICOM geometry and add geometry columns (default: disabled)"
        ),
    )
    parser.add_argument(
        "--split",
        choices=("train", "test"),
        default="train",
        help="Mayo Challenge split; ignored for the regular Mayo layout",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help=(
            "Optional log filename. Relative paths are written under "
            "--output-dir; absolute paths are used unchanged. The file is "
            "overwritten for each run."
        ),
    )

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Generate Mayo/Challenge rows or attach reconstruction paths."""
    global add_geometry_info
    parser = build_manifest_parser()
    args = _parse_manifest_args(parser, argv)
    add_geometry_info = args.add_geometry_info
    is_challenge = args.dataset == "challenge"
    is_reconstruction = args.dataset == "reconstruction"
    if (is_challenge or is_reconstruction) and not args.data_root:
        parser.error("--data-root is required for challenge and reconstruction modes")
    if is_reconstruction and not args.source_manifest:
        parser.error("--source-manifest is required when dataset is 'reconstruction'")
    args.data_root = args.data_root or "data/mayo"
    output_dir = Path(
        args.output_dir
        or (
            "processed_reconstruction"
            if is_reconstruction
            else "processed_mayo_challenge" if is_challenge else "processed_mayo"
        )
    )
    output_manifest = args.output_manifest or (
        "manifest_with_reconstruction.parquet"
        if is_reconstruction
        else f"manifest_challenge_{args.split}.parquet" if is_challenge else "manifest.parquet"
    )
    if Path(output_manifest).suffix.lower() not in {".parquet", ".pq"}:
        parser.error("--output-manifest must use the .parquet or .pq extension")
    output_csv = None if args.skip_csv_export else (
        args.output_csv or str(Path(output_manifest).with_suffix(".csv"))
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = None
    if args.log_file:
        log_path = Path(args.log_file).expanduser()
        if not log_path.is_absolute():
            log_path = output_dir / log_path
    configured_log_path = _configure_logging(args.log_level, log_path)
    if configured_log_path is not None:
        logger.info("Writing manifest log to %s", configured_log_path)

    if is_reconstruction:
        source_dataframe = load_manifest_dataframe(args.source_manifest)
        try:
            reconstruction_specs = _normalize_reconstruction_specs(
                args.reconstruction,
                method=args.method,
                reconstruction_root=args.reconstruction_root,
                filter_name=args.filter_name,
            )
        except ValueError as exc:
            parser.error(str(exc))
        updated_dataframe = add_multiple_reconstruction_paths(
            source_dataframe,
            reconstruction_specs,
            args.data_root,
            use_relative_path=args.use_relative_path,
        )
        matched_count = int(
            updated_dataframe.attrs.get("matched_reconstruction_count", 0)
        )
        if matched_count == 0:
            raise RuntimeError(
                "No reconstruction folders could be matched to source "
                "manifest patient_id/dose/slice_thickness/kernel rows"
            )
        output_path = output_dir / output_manifest
        csv_output_path = output_dir / output_csv if output_csv is not None else None
        write_manifest_table(
            updated_dataframe.to_dict("records"), output_path, csv_output_path
        )
        print(
            f"Updated recon_path for {matched_count} row(s); saved "
            f"{len(updated_dataframe)} total row(s) to {output_path}",
            flush=True,
        )
        return

    if is_challenge:
        dataset_label = f"Mayo Challenge {args.split}"
        scan_patients = lambda: scan_mayo_challenge_dataset(args.data_root, split=args.split)
        resolve_folders = lambda patient_id: _find_mayo_challenge_subfolders(
            args.data_root, patient_id, split=args.split
        )
        generate_case = lambda patient_id, dose: generate_challenge_manifest_for_patient(
            data_root=args.data_root,
            patient_id=patient_id,
            dose=dose,
            split=args.split,
            use_relative_path=args.use_relative_path,
        )
    else:
        dataset_label = "Mayo"
        scan_patients = lambda: scan_mayo_dataset(args.data_root)
        resolve_folders = lambda patient_id: _find_mayo_subfolders(
            os.path.join(args.data_root, patient_id.strip().upper())
        )
        generate_case = lambda patient_id, dose: generate_mayo_manifest_for_patient(
            data_root=args.data_root,
            patient_id=patient_id,
            dose=dose,
            use_relative_path=args.use_relative_path,
        )

    if args.patients:
        patient_ids = [p.strip().upper() for p in args.patients.split(",")]
    else:
        logger.info("Scanning %s dataset at %s...", dataset_label, args.data_root)
        patient_ids = scan_patients()
        logger.info(f"Found {len(patient_ids)} patients: {patient_ids}")

    if args.skip_count_summary:
        logger.info("Skipping Dataset DICOM File Count Summary.")
    else:
        log_dicom_file_counts(
            patient_ids,
            resolve_folders,
            output_dir
            / (args.output_counts or _default_count_summary_name(output_manifest)),
        )

    doses = ["fd", "ld"] if args.doses == "both" else [args.doses]
    all_entries = []
    cases = [(patient_id, dose) for patient_id in patient_ids for dose in doses]
    print(f"Starting {dataset_label} manifest generation: {len(cases)} case(s)", flush=True)
    for case_index, (patient_id, dose) in enumerate(cases, start=1):
        case_label = f"{patient_id}_{dose}"
        print(f"[{case_index}/{len(cases)}] Starting: {case_label}", flush=True)
        try:
            entries = generate_case(patient_id, dose)
            all_entries.extend(entries)
            print(f"[{case_index}/{len(cases)}] Completed: {case_label}", flush=True)
        except FileNotFoundError as e:
            logger.warning(f"Skipping {patient_id} ({dose}): {e}")
            print(f"[{case_index}/{len(cases)}] Skipped: {case_label}: {e}", flush=True)
        except Exception as e:
            logger.error(f"Error processing {patient_id} ({dose}): {e}", exc_info=True)
            print(f"[{case_index}/{len(cases)}] Failed: {case_label}: {e}", flush=True)
    if all_entries:
        output_path = output_dir / output_manifest
        csv_output_path = output_dir / output_csv if output_csv is not None else None
        write_manifest_table(all_entries, output_path, csv_output_path)

        logger.info("=" * 60)
        logger.info("%s Manifest Generation Summary", dataset_label)
        logger.info("=" * 60)
        logger.info(f"Total entries: {len(all_entries)}")

        for dose in doses:
            dose_entries = [e for e in all_entries if e["dose"] == dose]
            if dose_entries:
                logger.info(f"{dose.upper()}: {len(dose_entries)} rows")

        logger.info("-" * 60)
        for entry in all_entries:
            logger.info(
                "%s | %s | %s | %s | %s | %s",
                entry["patient_id"],
                entry["dose"],
                entry.get("slice_thickness", ""),
                entry.get("kernel", ""),
                entry["proj_path"],
                entry["img_path"],
            )
    else:
        logger.error("No manifest entries generated!")


if __name__ == "__main__":
    main()
