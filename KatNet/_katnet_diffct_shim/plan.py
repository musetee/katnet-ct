"""Deprecated compatibility shim for ``katnet_diffct.plan``; use ``KatNet.core.plan``."""

import warnings

warnings.warn(
    "'katnet_diffct' is deprecated and will be removed in a future release; import from 'KatNet' ('KatNet.core', 'KatNet.trajectory', 'KatNet.functional') instead.",
    DeprecationWarning,
    stacklevel=2,
)

from KatNet.core.plan import (  # noqa: E402, F401
    CF5GatherTable,
    KatsevichPlan,
    _build_cf3_grid,
    _build_td_mask,
    _build_wk_index_map,
    _safe_psi_over_tan_psi,
    _to_1d_float64,
    as_1d_tensor,
    build_cf5_gather_table,
    build_hilbert_fft,
    build_hilbert_matrix,
    build_td_mask,
    build_wk_index_map,
    default_psi_list,
)

__all__ = [
    "CF5GatherTable",
    "KatsevichPlan",
    "as_1d_tensor",
    "build_cf5_gather_table",
    "build_hilbert_fft",
    "build_hilbert_matrix",
    "build_td_mask",
    "build_wk_index_map",
    "default_psi_list",
    "_build_td_mask",
    "_build_wk_index_map",
]
