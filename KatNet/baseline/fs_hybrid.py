"""Frequency-split hybrid of an exact and a full-redundancy helical reconstruction.

Shechter et al., Med. Phys. 31(8):2230-2236, 2004 (doi:10.1118/1.1773622). Each axial
slice takes its low spatial frequencies from the exact reconstruction (Katsevich, free of
cone-beam artefacts) and its high frequencies from the full-redundancy one (WFBP, which
uses every measured ray and so has less noise):

    x_hybrid = x_wfbp + L_2D(x_katsevich - x_wfbp)

L_2D is a radial raised-cosine low-pass from f_lo to f_hi cycles/mm. The weights
of the two parts add to one at every frequency, so the fusion works on attenuation or HU
volumes alike. Both inputs must be on the same image grid, for example the Katsevich and
WFBP outputs of one recon_batch config::

    python -m KatNet.baseline.fs_hybrid --exact <kat>/reconstruction.tiff \
        --redundant <wfbp>/reconstruction.tiff --pixel-spacing 0.66 --output fs_hybrid.tiff
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def build_radial_cosine_lowpass_2d(
    ny: int,
    nx: int,
    dx_mm: float,
    *,
    fc_cyc_mm: float = 0.15,
    f_lo_cyc_mm: float = 0.10,
    f_hi_cyc_mm: float = 0.20,
) -> np.ndarray:
    """Return 2D rfft2 radial cosine-tapered low-pass weight mask in [0, 1].

    By construction, L(f) + (1 - L(f)) == 1.0 identically at every spatial frequency
    (exact partition of unity).
    """
    if not (0.0 <= f_lo_cyc_mm < f_hi_cyc_mm):
        raise ValueError(f"Require 0 <= f_lo < f_hi, got ({f_lo_cyc_mm}, {f_hi_cyc_mm}).")
    if dx_mm <= 0.0:
        raise ValueError(f"dx_mm must be positive, got {dx_mm}.")
    _ = fc_cyc_mm  # midpoint metadata; cosine ramp spans [f_lo, f_hi]
    fy = np.fft.fftfreq(int(ny), d=float(dx_mm))
    fx = np.fft.rfftfreq(int(nx), d=float(dx_mm))
    fr = np.hypot(fy[:, None], fx[None, :])
    w = np.zeros_like(fr, dtype=np.float64)
    w[fr <= f_lo_cyc_mm] = 1.0
    band = (fr > f_lo_cyc_mm) & (fr < f_hi_cyc_mm)
    t = (fr[band] - f_lo_cyc_mm) / (f_hi_cyc_mm - f_lo_cyc_mm)
    w[band] = 0.5 * (1.0 + np.cos(math.pi * t))
    return w


def fuse_frequency_split_2d(
    vol_exact: np.ndarray,
    vol_redundant: np.ndarray,
    dx_mm: float,
    *,
    fc_cyc_mm: float = 0.15,
    f_lo_cyc_mm: float = 0.10,
    f_hi_cyc_mm: float = 0.20,
) -> np.ndarray:
    """Apply slice-wise 2D radial cosine frequency-split fusion (Shechter et al., 2004).

    Works identically in linear attenuation (mm^-1) or HU because the operator is
    strictly affine with unit DC gain (partition-of-unity frequency weights).
    """
    a = np.asarray(vol_exact, dtype=np.float32)
    b = np.asarray(vol_redundant, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"Expected matching 3D volumes, got {a.shape} vs {b.shape}.")
    _, ny, nx = a.shape
    w_lp = build_radial_cosine_lowpass_2d(
        ny, nx, dx_mm, fc_cyc_mm=fc_cyc_mm, f_lo_cyc_mm=f_lo_cyc_mm, f_hi_cyc_mm=f_hi_cyc_mm
    )
    diff = (a - b).astype(np.float64, copy=False)
    low_diff = np.fft.irfft2(np.fft.rfft2(diff, axes=(-2, -1)) * w_lp[None, :, :], s=(ny, nx), axes=(-2, -1))
    return (b.astype(np.float64, copy=False) + low_diff).astype(np.float32)


def _dicom_pixel_spacing(path: Path) -> float | None:
    """In-plane spacing (mm) from the first DICOM file of a folder, if it records one."""
    if not path.is_dir():
        return None
    import pydicom

    for file in sorted(path.iterdir()):
        if file.is_file():
            try:
                spacing = getattr(pydicom.dcmread(str(file), stop_before_pixels=True), "PixelSpacing", None)
            except Exception:
                continue
            if spacing is not None:
                values = [float(v) for v in spacing]
                if not math.isclose(values[0], values[1], rel_tol=1e-4):
                    raise ValueError(f"Non-square pixels {values} in {path}; give --pixel-spacing")
                return values[0]
    return None


def build_parser() -> argparse.ArgumentParser:
    from KatNet.logging_utils import add_logging_arguments

    parser = argparse.ArgumentParser(description="Frequency-split hybrid (Shechter 2004) of two volumes on one grid")
    parser.add_argument("--exact", required=True, help="Exact reconstruction (e.g. Katsevich): DICOM folder or TIFF")
    parser.add_argument("--redundant", required=True,
                        help="Full-redundancy reconstruction (e.g. WFBP): DICOM folder or TIFF")
    parser.add_argument("--output", required=True, help="Output TIFF file, or a folder with --save-dicom")
    parser.add_argument("--pixel-spacing", type=float, default=None,
                        help="In-plane pixel spacing in mm (default: read from the DICOM input)")
    parser.add_argument("--f-low", type=float, default=0.10, help="Taper start in cycles/mm (default: 0.10)")
    parser.add_argument("--f-high", type=float, default=0.20, help="Taper end in cycles/mm (default: 0.20)")
    parser.add_argument("--save-dicom", action="store_true", help="Write DICOM slices instead of a TIFF")
    add_logging_arguments(parser)
    return parser


def main() -> None:
    from KatNet.io import _save_dicom_volume, load_image_volume, save_tiff
    from KatNet.logging_utils import configure_logging_from_args

    args = build_parser().parse_args()
    exact, redundant, output = Path(args.exact), Path(args.redundant), Path(args.output)
    configure_logging_from_args(
        args, default_log_file=(output if args.save_dicom else output.parent) / "katnet.log")
    spacing = args.pixel_spacing or _dicom_pixel_spacing(exact) or _dicom_pixel_spacing(redundant)
    if spacing is None:
        raise SystemExit("Pixel spacing unknown: give --pixel-spacing")
    hybrid = fuse_frequency_split_2d(load_image_volume(exact), load_image_volume(redundant), spacing,
                                     f_lo_cyc_mm=args.f_low, f_hi_cyc_mm=args.f_high)
    if args.save_dicom:
        _save_dicom_volume(hybrid, output, prefix="fshybrid")
        summary_path = output / "fs_hybrid_summary.json"
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        save_tiff(output, hybrid)
        summary_path = output.with_name(output.stem + "_summary.json")
    summary_path.write_text(json.dumps({
        "method": "FS-Hybrid (Shechter 2004)", "exact": str(exact), "redundant": str(redundant),
        "pixel_spacing_mm": spacing, "f_low_cyc_mm": args.f_low, "f_high_cyc_mm": args.f_high,
        "shape": list(hybrid.shape)}, indent=2), encoding="utf-8")
    logger.info("Saved FS-Hybrid volume to %s", output)


if __name__ == "__main__":
    main()
