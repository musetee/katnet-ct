"""Compatibility shim re-exporting ``dicom_ct_pd.scanner_cards.siemens_definition_flash``."""

from KatNet._dicom_ct_pd import ensure_dicom_ct_pd_importable

ensure_dicom_ct_pd_importable()

from dicom_ct_pd.scanner_cards.siemens_definition_flash import SiemensDefinitionFlashCard  # noqa: E402, F401
