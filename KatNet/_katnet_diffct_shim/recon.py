"""Deprecated compatibility shim for ``katnet_diffct.recon``; use ``KatNet.functional``."""

import warnings

warnings.warn(
    "'katnet_diffct' is deprecated and will be removed in a future release; import from 'KatNet' ('KatNet.core', 'KatNet.trajectory', 'KatNet.functional') instead.",
    DeprecationWarning,
    stacklevel=2,
)

from KatNet.functional import katsevich  # noqa: E402

__all__ = ["katsevich"]
