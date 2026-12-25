"""Production Katsevich reconstruction package."""

from importlib import import_module
import logging
from typing import Any

logging.getLogger(__name__).addHandler(logging.NullHandler())

__version__ = "0.1.0"

__all__ = [
    "HelixGeometry",
    "KatNet",
    "KatsevichPlan",
    "clinical_ffs_offsets",
    "configure_logging",
    "cylindrical_surface",
    "extract_helix_geometry",
    "flat_surface",
    "helical_trajectory",
    "katsevich",
    "katsevich_reconstruct_pipeline",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "HelixGeometry": (".trajectory", "HelixGeometry"),
    "KatNet": (".model", "KatNet"),
    "KatsevichPlan": (".core.plan", "KatsevichPlan"),
    "clinical_ffs_offsets": (".trajectory", "clinical_ffs_offsets"),
    "configure_logging": (".logging_utils", "configure_logging"),
    "cylindrical_surface": (".trajectory", "cylindrical_surface"),
    "extract_helix_geometry": (".trajectory", "extract_helix_geometry"),
    "flat_surface": (".trajectory", "flat_surface"),
    "helical_trajectory": (".trajectory", "helical_trajectory"),
    "katsevich": (".functional", "katsevich"),
    "katsevich_reconstruct_pipeline": (".katnet_main", "katsevich_reconstruct_pipeline"),
}


def __getattr__(name: str) -> Any:
    """Load reconstruction APIs lazily so dataset utilities stay lightweight."""
    try:
        module_name, attribute_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    return getattr(import_module(module_name, __name__), attribute_name)


def __dir__() -> list[str]:
    """List module attributes including lazy exports."""
    return sorted(set(globals()) | set(__all__))
