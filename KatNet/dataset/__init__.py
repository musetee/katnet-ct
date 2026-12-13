"""DICOM-CT-PD readers and geometry construction for KatNet."""

from importlib import import_module
from typing import Any

from KatNet._dicom_ct_pd import ensure_dicom_ct_pd_importable

ensure_dicom_ct_pd_importable()

__all__ = [
    "build_geometry_dict",
    "discover_mayo_2020_cases",
    "discover_mayo_challenge_2016_cases",
    "load_scan_from_paths",
    "load_manifest_dataframe",
    "load_scan_manifest_csv",
    "make_scan_manifest_loader",
    "read_dicom",
    "read_dicom_img",
    "read_dicom_img_geometry",
    "read_proj_headers",
    "read_proj_slice",
    "ScanManifestDataset",
]


_LAZY_EXPORTS = {
    "build_geometry_dict": (".geometry", "build_geometry_dict"),
    "discover_mayo_2020_cases": (
        ".mayo_2020_dataset", "discover_mayo_2020_cases"
    ),
    "discover_mayo_challenge_2016_cases": (
        ".mayo_challenge_2016_dataset", "discover_mayo_challenge_2016_cases"
    ),
    "load_scan_from_paths": (".mayo_2020_dataset", "load_scan_from_paths"),
    "load_manifest_dataframe": (".manifest", "load_manifest_dataframe"),
    "load_scan_manifest_csv": (".manifest", "load_scan_manifest_csv"),
    "make_scan_manifest_loader": (".manifest", "make_scan_manifest_loader"),
    "read_dicom": (".read_proj", "read_dicom"),
    "read_dicom_img": (".read_img", "read_dicom_img"),
    "read_dicom_img_geometry": (".read_img", "read_dicom_img_geometry"),
    "read_proj_headers": (".read_proj", "read_proj_headers"),
    "read_proj_slice": (".read_proj", "read_proj_slice"),
    "ScanManifestDataset": (".manifest", "ScanManifestDataset"),
}


def __getattr__(name: str) -> Any:
    """Load DICOM-dependent helpers only when they are requested."""
    try:
        module_name, attribute_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from exc
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value
