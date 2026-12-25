"""Deprecated compatibility shim for ``katnet_diffct``; import from ``KatNet`` instead."""

import warnings

warnings.warn(
    "'katnet_diffct' is deprecated and will be removed in a future release; import from 'KatNet' ('KatNet.core', 'KatNet.trajectory', 'KatNet.functional') instead.",
    DeprecationWarning,
    stacklevel=2,
)

from KatNet.core.plan import KatsevichPlan  # noqa: E402
from KatNet.functional import katsevich  # noqa: E402
from KatNet.trajectory import (  # noqa: E402
    HelixGeometry,
    clinical_ffs_offsets,
    cylindrical_surface,
    extract_helix_geometry,
    flat_surface,
    helical_trajectory,
)

__version__ = "0.1.0"

__all__ = [
    "HelixGeometry",
    "KatsevichPlan",
    "clinical_ffs_offsets",
    "cylindrical_surface",
    "extract_helix_geometry",
    "flat_surface",
    "helical_trajectory",
    "katsevich",
]
