"""Deprecated compatibility shim for ``katnet_diffct.geometry``; use ``KatNet.trajectory``."""

import warnings

warnings.warn(
    "'katnet_diffct' is deprecated and will be removed in a future release; import from 'KatNet' ('KatNet.core', 'KatNet.trajectory', 'KatNet.functional') instead.",
    DeprecationWarning,
    stacklevel=2,
)

from KatNet.trajectory import (  # noqa: E402, F401
    HelixGeometry,
    _detector_grids,
    _is_parameterized,
    _surface_offsets,
    _uniform_axis,
    clinical_ffs_offsets,
    cylindrical_surface,
    extract_helix_geometry,
    flat_surface,
    helical_trajectory,
)

__all__ = [
    "HelixGeometry",
    "clinical_ffs_offsets",
    "cylindrical_surface",
    "extract_helix_geometry",
    "flat_surface",
    "helical_trajectory",
]
