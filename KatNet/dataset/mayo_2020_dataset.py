"""Mayo 2020 DICOM-CT-PD folder discovery and case loading."""

import logging
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..io import LoadedReconstructionScan, load_reconstruction_scan
from .geometry import build_geometry_dict
from .read_img import _resolve_count_img, read_dicom_img
from .read_proj import _resolve_count, read_dicom


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Mayo2020Case:
    patient_id: str
    patient_root: Path
    projection_full_dose: Path | None
    projection_low_dose: Path | None
    image_full_dose: Path | None
    image_low_dose: Path | None


def load_scan_from_paths(
    proj_folder: str,
    img_folder: str,
    if_reverse_projection_order: bool = True,
    projection_downsample_factor: int = 1,
):
    idx_proj_start, idx_proj_stop = 0, _resolve_count(proj_folder)
    sinogram_swapped, proj_parser = read_dicom(
        idx_proj_start,
        idx_proj_stop,
        proj_folder,
        projection_downsample_factor=projection_downsample_factor,
    )

    idx_img_start, idx_img_stop = 0, _resolve_count_img(img_folder)
    ref_imgs, img_parser = read_dicom_img(idx_img_start, idx_img_stop, img_folder)

    ref_imgs = np.transpose(ref_imgs, (0, 2, 1))

    # Reverse the order, to make sure the reconstructed image in correct angle
    sinogram_swapped = np.ascontiguousarray(sinogram_swapped[:, :, ::-1])
    
    if if_reverse_projection_order:
        logger.info("Reversing projection order")
        sinogram_swapped = np.ascontiguousarray(sinogram_swapped[::-1, :, :])

    geometry_dict = build_geometry_dict(proj_parser, img_parser, if_reverse_projection_order)
    geometry = SimpleNamespace(**geometry_dict)

    return sinogram_swapped, ref_imgs, geometry


def _classify_case_directories(patient_root: Path) -> dict[str, Path | None]:
    found: dict[str, Path | None] = {
        "projection_full_dose": None,
        "projection_low_dose": None,
        "image_full_dose": None,
        "image_low_dose": None,
    }
    for folder in patient_root.rglob("*"):
        if not folder.is_dir():
            continue
        name = folder.name.casefold()
        is_full = "full" in name and "dose" in name
        is_low = ("low" in name or "quarter" in name) and "dose" in name
        if "projection" in name:
            key = "projection_full_dose" if is_full else (
                "projection_low_dose" if is_low else None
            )
        elif "image" in name:
            key = "image_full_dose" if is_full else (
                "image_low_dose" if is_low else None
            )
        else:
            key = None
        if key is not None and found[key] is None:
            found[key] = folder
    return found


def discover_mayo_2020_cases(data_root: str | Path) -> list[Mayo2020Case]:
    """Discover patient projection/image folders below a Mayo 2020 root."""
    root = Path(data_root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Mayo 2020 data root does not exist: {root}")
    cases = []
    for patient_root in sorted(path for path in root.iterdir() if path.is_dir()):
        paths = _classify_case_directories(patient_root)
        if not paths["projection_full_dose"] and not paths["projection_low_dose"]:
            continue
        cases.append(Mayo2020Case(
            patient_id=patient_root.name,
            patient_root=patient_root,
            **paths,
        ))
    return cases


__all__ = [
    "LoadedReconstructionScan",
    "Mayo2020Case",
    "discover_mayo_2020_cases",
    "load_reconstruction_scan",
    "load_scan_from_paths",
]
