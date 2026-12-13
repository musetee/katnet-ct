"""Compatibility shim re-exporting ``dicom_ct_pd.scanner_cards.registry``."""

from KatNet._dicom_ct_pd import ensure_dicom_ct_pd_importable

ensure_dicom_ct_pd_importable()

from dicom_ct_pd.scanner_cards.registry import (  # noqa: E402, F401
    DEFAULT_CARD,
    LEGACY_PLUGIN_ENV_VAR,
    PLUGIN_ENV_VAR,
    PLUGIN_ENV_VARS,
    SCANNER_CARDS,
    _import_plugin_file,
    _normalize,
    load_scanner_card_plugins,
    register_scanner_card,
    select_scanner_card,
)
