"""Deprecated compatibility shim for ``katnet_diffct.rebinning``; use ``KatNet.core.rebinning``."""

import warnings

warnings.warn(
    "'katnet_diffct' is deprecated and will be removed in a future release; import from 'KatNet' ('KatNet.core', 'KatNet.trajectory', 'KatNet.functional') instead.",
    DeprecationWarning,
    stacklevel=2,
)

from KatNet.core.rebinning import (  # noqa: E402
    _build_td_mask,
    _build_wk_index_map,
    build_td_mask,
    build_wk_index_map,
)

__all__ = [
    "build_wk_index_map",
    "build_td_mask",
    "_build_wk_index_map",
    "_build_td_mask",
]
