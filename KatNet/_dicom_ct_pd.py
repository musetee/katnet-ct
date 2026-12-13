"""Locate the standalone ``dicom_ct_pd`` reader and geometry package.

When the sibling ``dicom_ct_pd/src`` directory is present in this repository,
it is preferred (prepended to ``sys.path``) so neither the top-level
``dicom_ct_pd/`` packaging directory (PEP-420 namespace) nor a stale
non-editable ``pip install ./dicom_ct_pd`` can shadow the repository sources.
Outside a repo checkout, any installed ``dicom_ct_pd`` providing
``dicom_ct_pd.geometry`` is used directly.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path


def _has_dicom_ct_pd() -> bool:
    existing = sys.modules.get("dicom_ct_pd")
    if existing is not None and getattr(existing, "__file__", None) is None:
        return False
    try:
        spec = importlib.util.find_spec("dicom_ct_pd.geometry")
    except (ModuleNotFoundError, ValueError):
        return False
    return spec is not None and spec.origin is not None


def ensure_dicom_ct_pd_importable() -> None:
    sibling_src = Path(__file__).resolve().parent.parent / "dicom_ct_pd" / "src"
    if sibling_src.is_dir():
        src_str = str(sibling_src)
        existing = sys.modules.get("dicom_ct_pd")
        existing_file = getattr(existing, "__file__", None) if existing is not None else None
        if existing_file is not None and Path(existing_file).resolve().is_relative_to(sibling_src.resolve()):
            return
        if src_str not in sys.path:
            sys.path.insert(0, src_str)
        elif sys.path[0] != src_str:
            sys.path.remove(src_str)
            sys.path.insert(0, src_str)
        # Drop any PEP-420 namespace placeholder or stale external module so
        # Python resolves the sibling package cleanly.
        if existing is not None and (existing_file is None or not _has_dicom_ct_pd()):
            for name in [k for k in sys.modules if k == "dicom_ct_pd" or k.startswith("dicom_ct_pd.")]:
                del sys.modules[name]
        importlib.invalidate_caches()
    if not _has_dicom_ct_pd():
        raise ImportError(
            "Standalone dicom_ct_pd package (dicom_ct_pd.geometry) not found; install "
            "'./dicom_ct_pd' or keep dicom_ct_pd/src alongside the KatNet package"
        )
