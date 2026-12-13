"""Compatibility shim re-exporting ``dicom_ct_pd.scanner_cards.base``."""

from KatNet._dicom_ct_pd import ensure_dicom_ct_pd_importable

ensure_dicom_ct_pd_importable()

from dicom_ct_pd.scanner_cards.base import (  # noqa: E402, F401
    DetectorGeometry,
    GeometryContext,
    ImageGridInput,
    ImagePlacement,
    ReconstructionGrid,
    ScannerCard,
    _signed_lps_z_spacing,
    image_orientation_col_sign,
    image_orientation_row_sign,
)
