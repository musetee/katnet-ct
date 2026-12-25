"""Deprecated compatibility shim for ``katnet_diffct.backprojection``; use ``KatNet.core.backprojection``."""

import warnings

warnings.warn(
    "'katnet_diffct' is deprecated and will be removed in a future release; import from 'KatNet' ('KatNet.core', 'KatNet.trajectory', 'KatNet.functional') instead.",
    DeprecationWarning,
    stacklevel=2,
)

from KatNet.core.backprojection import (  # noqa: E402
    backproject_chunk,
    katsevich_backproject,
)

__all__ = [
    "backproject_chunk",
    "katsevich_backproject",
]
