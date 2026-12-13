"""Standalone pure-NumPy DICOM-CT-PD helical CT reader and geometry package."""

from .ffs_geometry import (
    FocalSpotGeometryError,
    check_alternating_offsets,
    check_uniform_helix,
    physical_coordinates_np,
    reconstruction_radius,
    resampling_indices_np,
    sub_helix_geometry,
    view_offsets,
)
from .geometry import build_geometry_dict
from .read_img import (
    ImageDicomParser,
    extract_dicom_datahead_to_img_parser,
    read_dicom_img,
    read_dicom_img_geometry,
)
from .read_proj import (
    DicomParser,
    compute_signed_helical_pitch,
    extract_dicom_datahead_to_proj_parser,
    read_dicom,
    read_proj_headers,
    read_proj_slice,
    read_projections,
    unpack_float_array_tag,
    unpack_tag,
)
from .scanner_cards import (
    DefaultDicomCtPdCard,
    GEDiscoveryCT750Card,
    GeometryCalibration,
    ScannerCard,
    SiemensDefinitionFlashCard,
    load_scanner_card_plugins,
    register_scanner_card,
    select_scanner_card,
)
from .vector_geometry import (
    VectorGeometry,
    build_vector_geometry,
    reconstruction_voxel_spacing_mm,
    shifted_source_np,
    solver_grid,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DefaultDicomCtPdCard",
    "DicomParser",
    "FocalSpotGeometryError",
    "GEDiscoveryCT750Card",
    "GeometryCalibration",
    "ImageDicomParser",
    "ScannerCard",
    "SiemensDefinitionFlashCard",
    "VectorGeometry",
    "build_geometry_dict",
    "build_vector_geometry",
    "check_alternating_offsets",
    "check_uniform_helix",
    "compute_signed_helical_pitch",
    "extract_dicom_datahead_to_img_parser",
    "extract_dicom_datahead_to_proj_parser",
    "load_scanner_card_plugins",
    "physical_coordinates_np",
    "read_dicom",
    "read_dicom_img",
    "read_dicom_img_geometry",
    "read_proj_headers",
    "read_proj_slice",
    "read_projections",
    "reconstruction_radius",
    "reconstruction_voxel_spacing_mm",
    "register_scanner_card",
    "resampling_indices_np",
    "select_scanner_card",
    "shifted_source_np",
    "solver_grid",
    "sub_helix_geometry",
    "unpack_float_array_tag",
    "unpack_tag",
    "view_offsets",
]
