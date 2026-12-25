"""Fixed frequency-window construction for Katsevich CF4 filtering.

Delegates to the single-source-of-truth implementation in
``KatNet.core.windows``.
"""

from __future__ import annotations

from ..core.windows import _build_frequency_window, build_frequency_window

__all__ = ["build_frequency_window", "_build_frequency_window"]
