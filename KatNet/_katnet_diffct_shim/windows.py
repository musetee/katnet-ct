"""Deprecated compatibility shim for ``katnet_diffct.windows``; use ``KatNet.core.windows``."""

import warnings

warnings.warn(
    "'katnet_diffct' is deprecated and will be removed in a future release; import from 'KatNet' ('KatNet.core', 'KatNet.trajectory', 'KatNet.functional') instead.",
    DeprecationWarning,
    stacklevel=2,
)

from KatNet.core.windows import (  # noqa: E402, F401
    _build_frequency_window,
    _sinc,
    build_frequency_window,
)

__all__ = [
    "build_frequency_window",
    "_build_frequency_window",
]
