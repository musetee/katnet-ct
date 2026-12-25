"""Deprecated compatibility shim for ``katnet_diffct.filtering``; use ``KatNet.core.filtering``."""

import warnings

warnings.warn(
    "'katnet_diffct' is deprecated and will be removed in a future release; import from 'KatNet' ('KatNet.core', 'KatNet.trajectory', 'KatNet.functional') instead.",
    DeprecationWarning,
    stacklevel=2,
)

from KatNet.core.filtering import (  # noqa: E402, F401
    SlidingFilteredCache,
    _call_hilbert_adapter,
    cf1_derivative_curve,
    cf1_derivative_flat,
    cf345_filter,
)

__all__ = [
    "SlidingFilteredCache",
    "cf1_derivative_curve",
    "cf1_derivative_flat",
    "cf345_filter",
]
