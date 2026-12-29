"""Reconstruct a CT volume using the shared projection and geometry loader."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

from KatNet.model import KatNet
from KatNet.logging_utils import add_logging_arguments, configure_logging_from_args
from KatNet.io import (
    apply_reconstruction_hu_calibration,
    load_reconstruction_scan,
    save_tiff,
    _save_dicom_volume,
)
from types import SimpleNamespace

logger = logging.getLogger(__spec__.name if __spec__ is not None else __name__)

def reconstruct_volume(
        sinogram: torch.Tensor,
        volume_shape: tuple[int, int, int],
        geometry: SimpleNamespace,
        args: argparse.Namespace,
        device: torch.device,
        *,
        proj_parser=None,
        output_dir: str | Path = ".",
        ) -> torch.Tensor:
    """Katsevich reconstruction ``(z, y, x)`` in attenuation units, before HU calibration.

    ``args.ffs`` selects how a flying focal spot is treated: ``nominal`` (all
    views on the nominal helix), ``two-helix`` (each focal position on its own
    helix, mean of the two volumes; needs ``proj_parser``), or one of its
    controls on the nominal helix: ``split`` (the same split, offsets ignored)
    and ``split-smoothed`` (the split plus the smoothing of the two-helix
    resampling; needs ``proj_parser``).
    """
    from KatNet.dataset.ffs_helix import MODES, check_uniform_helix, sub_helices, view_offsets

    mode = getattr(args, "ffs", "nominal")
    if mode not in MODES:
        raise ValueError(f"ffs must be one of {MODES}")
    if mode == "nominal":
        parts = [(sinogram, geometry)]
    else:
        reverse = bool(getattr(args, "if_reverse_projection_order", False))
        offsets = (np.zeros((sinogram.shape[0], 3)) if mode == "split"
                   else view_offsets(proj_parser, sinogram.shape[0], reverse_views=reverse))
        if mode != "split" and hasattr(proj_parser, "angles") and hasattr(proj_parser, "z_positions"):
            tolerance = getattr(args, "ffs_z_tolerance", None)
            check_uniform_helix(proj_parser.angles, proj_parser.z_positions,
                                **({} if tolerance is None else {"z_tolerance": float(tolerance)}))
        parts = [(part.sinogram, part.geometry) for part in sub_helices(sinogram, geometry, offsets, mode=mode)]
    dtype = torch.float32
    model = KatNet(
        filter_name=args.filter_name,
        cf5_col_chunk=args.cf5_col_chunk,
        backproject_lambda_chunk_size=args.backproject_lambda_chunk_size,
        lambda_range_method=args.lambda_range_method,
        dtype=dtype,
        accelerated=bool(getattr(args, "accelerated", False)),
    ).to(device).eval()
    recon = None
    with torch.inference_mode():
        for part_sinogram, part_geometry in parts:
            volume = model(
                sinogram=torch.as_tensor(part_sinogram, dtype=dtype, device="cpu"),
                geometry=part_geometry,
                recon_num=volume_shape[0],
                device=device,
                hu_calibration=False,
                z_chunk_size=args.z_chunk_size,
                cf_batch_size=args.cf_batch_size,
                out_dir=output_dir,
                save_rebin_map=args.save_rebin_map,
                stream_filtering=getattr(args, "stream_filtering", True),
                save_timing_log=True,
            )
            recon = volume if recon is None else recon + volume
    return recon / len(parts)


def kat_recon(
        sinogram_np: np.ndarray, 
        volume_shape: tuple[int, int, int], 
        geometry: SimpleNamespace, 
        args: argparse.Namespace,
        proj_parser=None,
        ) -> Path:
    """Run Katsevich reconstruction and save the resulting volume."""
    if not torch.cuda.is_available():
        raise RuntimeError("This experimental reconstruction requires a CUDA GPU")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    explicit_reconstruction_dir = getattr(args, "reconstruction_output_dir", None)
    reconstruction_dir = (
        Path(explicit_reconstruction_dir)
        if explicit_reconstruction_dir is not None
        else output_dir / args.dicom_subfolder
    )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = torch.float32


    sinogram = torch.as_tensor(sinogram_np, dtype=dtype, device="cpu")
    recon = reconstruct_volume(sinogram, volume_shape, geometry, args, device,
                               proj_parser=proj_parser, output_dir=output_dir)

    recon, calibration_info = apply_reconstruction_hu_calibration(recon, geometry, args)
    logger.info("Calibration info: %s", calibration_info)
    volume = recon.cpu().numpy().astype(np.float32)
    window_center = window_width = None
    if args.dicom_window is not None:
        window_low, window_high = args.dicom_window
        if window_high <= window_low:
            raise ValueError("--dicom-window HIGH must be greater than LOW")
        window_center = 0.5 * (window_low + window_high)
        window_width = window_high - window_low
        logger.info(
            "Saving DICOM with WindowCenter=%.3f, WindowWidth=%.3f",
            window_center,
            window_width,
        )
    if args.save_dicom:
        _save_dicom_volume(
            volume,
            reconstruction_dir,
            prefix="recon",
            window_center=window_center,
            window_width=window_width,
        )
        reconstruction_path = reconstruction_dir
    else:
        if explicit_reconstruction_dir is None:
            reconstruction_path = output_dir / f"{args.dicom_subfolder}.tiff"
        else:
            reconstruction_dir.mkdir(parents=True, exist_ok=True)
            reconstruction_path = reconstruction_dir / "reconstruction.tiff"
        save_tiff(reconstruction_path, volume)
    logger.info(
        "Saved reconstruction %s with shape %s",
        reconstruction_path,
        volume.shape,
    )
    return output_dir

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Katsevich reconstruction from projection DICOMs without reference images"
    )
    parser.add_argument("--proj-folder", required=True, help="Folder containing projection .dcm files")
    parser.add_argument( "--img-folder", default=None, help="Optional image DICOM folder used only for reconstruction volume metadata", )
    parser.add_argument("--read-img-number", type=int, default=None, help="Number of image files to read (if not reading all)")
    parser.add_argument(
        "--projection-downsample-factor", type=int, default=1,
        help="Read every Nth projection DICOM and reduce views per turn by N",
    )
    parser.add_argument("--output-dir", default="outputs/katsevich_recon_trial")
    parser.add_argument("--dicom-subfolder", default="dicom")
    parser.add_argument(
        "--image-shape", nargs=3, type=int, default=None, metavar=("SLICES", "ROWS", "COLS")
    )
    parser.add_argument(
        "--image-position-first", nargs=3, type=float, default=None, metavar=("X", "Y", "Z")
    )
    parser.add_argument(
        "--image-position-last", nargs=3, type=float, default=None, metavar=("X", "Y", "Z")
    )
    parser.add_argument(
        "--pixel-spacing", nargs=2, type=float, default=(0.5, 0.5), metavar=("ROW_MM", "COL_MM")
    )
    parser.add_argument("--z-pixel-spacing", type=float, default=1.0, metavar="Z_MM")
    parser.add_argument("--table-height", type=float, default = 0.0)
    parser.add_argument(
        "--reconstruction-target-center",
        nargs=3,
        type=float,
        default=(0.0, 0.0, 0.0),
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument(
        "--detector-cols-center", type=float, default=None,
        help="Detector column centre replacing the scanner card value, e.g. from KatNet.baseline.calibrate_center",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--filter-name", default="none"
    )
    parser.add_argument("--cf5-col-chunk", type=int, default=128)
    parser.add_argument("--cf-batch-size", type=int, default=256)
    parser.add_argument(
        "--stream-filtering",
        action="store_true",
        help=(
            "Filter only the projection interval needed by each z chunk instead "
            "of storing the full filtered sinogram on the GPU"
        ),
    )
    parser.add_argument("--z-chunk-size", type=int, default=4)
    parser.add_argument("--backproject-lambda-chunk-size", type=int, default=64)
    parser.add_argument(
        "--lambda-range-method",
        choices=["pi_line", "approx_pi_line", "td_window"],
        default="pi_line",
        help="Method to determine lambda range for backprojection",
    )
    parser.add_argument(
        "--accelerated",
        action="store_true",
        help=(
            "Enable opt-in exact active-slice skipping, z-invariant transverse "
            "hoisting, and the high-precision PI-line angular step"
        ),
    )
    parser.add_argument("--no-hu-calibration", action="store_true")
    parser.add_argument("--manual-calibration", action="store_true")
    parser.add_argument("--a", type=float, default=None, help="Manual HU slope")
    parser.add_argument("--b", type=float, default=None, help="Manual HU intercept")
    parser.add_argument("--save-dicom", action="store_true")
    parser.add_argument("--save-rebin-map", action="store_true")
    parser.add_argument("--if-reverse-projection-order", action="store_true")
    parser.add_argument("--ffs", choices=("nominal", "split", "split-smoothed", "two-helix"), default="nominal",
                        help="Flying focal spot: nominal helix, two focal-position helices, or a control "
                             "(the split alone, or the split with the smoothing of the two-helix resampling)")
    parser.add_argument(
        "--dicom-window",
        nargs=2,
        type=float,
        default=None,
        metavar=("LOW", "HIGH"),
        help="Optional DICOM default display window, e.g. --dicom-window -110 190",
    )
    add_logging_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args=parse_args()
    log_path = configure_logging_from_args(
        args,
        default_log_file=Path(args.output_dir) / "katnet.log",
    )
    if log_path is not None:
        logger.info("Diagnostic log: %s", log_path)
    loaded = load_reconstruction_scan(
        args.proj_folder,
        img_folder=args.img_folder,
        read_img_number=args.read_img_number,
        reverse_projection_order=args.if_reverse_projection_order,
        projection_downsample_factor=args.projection_downsample_factor,
        image_shape=args.image_shape,
        image_position_first=args.image_position_first,
        image_position_last=args.image_position_last,
        z_pixel_spacing=args.z_pixel_spacing,
        table_height=args.table_height,
        reconstruction_target_center=args.reconstruction_target_center,
        pixel_spacing=args.pixel_spacing,
        detector_cols_center=args.detector_cols_center,
    )
    logger.info(
        "Loaded %d projections; reconstruction shape=%s, projection shape=%s",
        loaded.sinogram.shape[0],
        loaded.volume_shape,
        loaded.sinogram.shape,
    )

    kat_recon(
        sinogram_np=loaded.sinogram,
        volume_shape=loaded.volume_shape,
        geometry=loaded.geometry,
        args=args,
        proj_parser=loaded.proj_parser,
    )


if __name__ == "__main__":
    main()
