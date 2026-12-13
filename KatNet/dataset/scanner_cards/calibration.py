"""Compatibility shim re-exporting ``dicom_ct_pd.scanner_cards.calibration``."""

from KatNet._dicom_ct_pd import ensure_dicom_ct_pd_importable

ensure_dicom_ct_pd_importable()

from dicom_ct_pd.scanner_cards.calibration import (  # noqa: E402, F401
    ALL_PARAMETERS,
    NEUTRAL_CALIBRATION,
    OPTIONAL_PARAMETERS,
    PARAMETERS,
    GeometryCalibration,
    _cache,
    read_calibration_csv,
)
from dicom_ct_pd.scanner_cards.calibration import __all__  # noqa: E402, F401
