"""Deprecated compatibility shim for ``katnet_diffct.pi_line``; use ``KatNet.core.pi_line``."""

import warnings

warnings.warn(
    "'katnet_diffct' is deprecated and will be removed in a future release; import from 'KatNet' ('KatNet.core', 'KatNet.trajectory', 'KatNet.functional') instead.",
    DeprecationWarning,
    stacklevel=2,
)

from KatNet.core.pi_line import (  # noqa: E402
    ApproximatePiLineWeights,
    PiLineIndexTheta,
    estimate_lambda_range,
    find_lambda_range_by_approximate_pi_line,
    find_lambda_range_by_pi_line,
    search_sorted_dec_and_inc_sequence,
)

__all__ = [
    "ApproximatePiLineWeights",
    "PiLineIndexTheta",
    "estimate_lambda_range",
    "find_lambda_range_by_approximate_pi_line",
    "find_lambda_range_by_pi_line",
    "search_sorted_dec_and_inc_sequence",
]
