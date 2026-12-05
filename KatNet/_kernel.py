"""Locate the shared ``katnet_diffct`` Katsevich kernel package.

When the sibling ``katnet_diffct/src`` directory is present in this repository,
it is preferred (prepended to ``sys.path``) so neither the top-level
``katnet_diffct/`` packaging directory (PEP-420 namespace) nor a stale
non-editable ``pip install ./katnet_diffct`` can shadow the unified kernel.
Outside a repo checkout, any installed ``katnet_diffct`` providing
``katnet_diffct.plan`` is used directly.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path


def _has_unified_kernel() -> bool:
    existing = sys.modules.get("katnet_diffct")
    if existing is not None and getattr(existing, "__file__", None) is None:
        return False
    try:
        spec = importlib.util.find_spec("katnet_diffct.plan")
    except (ModuleNotFoundError, ValueError):
        return False
    return spec is not None and spec.origin is not None


def ensure_kernel_importable() -> None:
    sibling_src = Path(__file__).resolve().parent.parent / "katnet_diffct" / "src"
    if sibling_src.is_dir():
        src_str = str(sibling_src)
        existing = sys.modules.get("katnet_diffct")
        existing_file = getattr(existing, "__file__", None) if existing is not None else None
        if existing_file is not None and Path(existing_file).resolve().is_relative_to(sibling_src.resolve()):
            return
        if src_str not in sys.path:
            sys.path.insert(0, src_str)
        elif sys.path[0] != src_str:
            sys.path.remove(src_str)
            sys.path.insert(0, src_str)
        # Drop any namespace placeholder or stale pre-unification katnet_diffct
        # module so Python resolves the sibling unified kernel cleanly.
        if existing is not None and (existing_file is None or not _has_unified_kernel()):
            for name in [k for k in sys.modules if k == "katnet_diffct" or k.startswith("katnet_diffct.")]:
                del sys.modules[name]
        importlib.invalidate_caches()
    if not _has_unified_kernel():
        raise ImportError(
            "Unified katnet_diffct kernel (katnet_diffct.plan) not found; install "
            "'./katnet_diffct' or keep katnet_diffct/src alongside the KatNet package"
        )
