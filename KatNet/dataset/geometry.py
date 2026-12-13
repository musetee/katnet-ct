"""Compatibility shim re-exporting ``dicom_ct_pd.geometry``."""

from KatNet._dicom_ct_pd import ensure_dicom_ct_pd_importable

ensure_dicom_ct_pd_importable()

from dicom_ct_pd.geometry import (  # noqa: E402, F401
    _ScaledTableFeed,
    _table_feed_scale,
    build_geometry_dict,
)
from dicom_ct_pd.geometry import __all__  # noqa: E402, F401
