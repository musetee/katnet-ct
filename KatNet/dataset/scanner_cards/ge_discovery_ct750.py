"""Compatibility shim re-exporting ``dicom_ct_pd.scanner_cards.ge_discovery_ct750``."""

from KatNet._dicom_ct_pd import ensure_dicom_ct_pd_importable

ensure_dicom_ct_pd_importable()

from dicom_ct_pd.scanner_cards.ge_discovery_ct750 import GEDiscoveryCT750Card  # noqa: E402, F401
