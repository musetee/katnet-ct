"""Production Katsevich reconstruction package."""

import logging
from typing import Any

logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = ["KatNet", "configure_logging", "katsevich_reconstruct_pipeline"]


def __getattr__(name: str) -> Any:
    """Load reconstruction APIs lazily so dataset utilities stay lightweight."""
    if name == "KatNet":
        from .model import KatNet

        return KatNet
    if name == "configure_logging":
        from .logging_utils import configure_logging

        return configure_logging
    if name == "katsevich_reconstruct_pipeline":
        from .katnet_main import katsevich_reconstruct_pipeline

        return katsevich_reconstruct_pipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
