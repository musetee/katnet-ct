"""Compatibility shim re-exporting ``dicom_ct_pd.read_proj``."""

from KatNet._dicom_ct_pd import ensure_dicom_ct_pd_importable

ensure_dicom_ct_pd_importable()

from dicom_ct_pd.read_proj import (  # noqa: E402, F401
    DicomParser,
    _natural_file_name_key,
    _naturally_sorted_file_names,
    _resolve_count,
    compute_signed_helical_pitch,
    extract_dicom_datahead_to_proj_parser,
    read_dicom,
    read_proj_headers,
    read_proj_slice,
    read_projections,
    unpack_float_array_tag,
    unpack_tag,
)
from dicom_ct_pd.read_proj import __all__  # noqa: E402, F401
