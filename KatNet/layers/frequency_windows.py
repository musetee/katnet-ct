"""Fixed frequency-window construction for Katsevich CF4 filtering.

Delegates to the single-source-of-truth implementation in
``katnet_diffct.windows``.
"""

from __future__ import annotations

from .._kernel import ensure_kernel_importable

ensure_kernel_importable()

from katnet_diffct.windows import _build_frequency_window, build_frequency_window

__all__ = ["build_frequency_window", "_build_frequency_window"]
