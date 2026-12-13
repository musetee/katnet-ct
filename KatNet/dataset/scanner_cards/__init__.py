"""Compatibility shim re-exporting ``dicom_ct_pd.scanner_cards``."""

from KatNet._dicom_ct_pd import ensure_dicom_ct_pd_importable

ensure_dicom_ct_pd_importable()

from dicom_ct_pd.scanner_cards import (  # noqa: E402, F401
    DefaultDicomCtPdCard,
    GEDiscoveryCT750Card,
    GeometryCalibration,
    ScannerCard,
    SiemensDefinitionFlashCard,
    load_scanner_card_plugins,
    register_scanner_card,
    select_scanner_card,
)
from dicom_ct_pd.scanner_cards import __all__  # noqa: E402, F401
