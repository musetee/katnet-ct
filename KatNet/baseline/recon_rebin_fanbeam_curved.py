"""Custom curved-detector fan-beam FBP for rebinned helical projections.

This script is matched to ``rebinning.py``.  The rebinner returns a fan-beam
sinogram with shape::

    (angles_per_2pi, detector_cols, z_slices)

where the detector column coordinate is the curved-detector fan angle in
radians.  ASTRA's 2D FBP supports ``fanflat`` but not an arc detector, so this
file implements the missing curved-detector filtering/backprojection baseline.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from KatNet.layers.fdk_filter_windows import build_frequency_window
from KatNet.logging_utils import (
    add_logging_arguments,
    configure_logging_from_args,
    is_console_logging_enabled,
)
from KatNet.io import (
    apply_reconstruction_hu_calibration,
    load_reconstruction_scan,
    _save_dicom_volume,
    save_tiff,
)
from tqdm import tqdm
logger = logging.getLogger(__spec__.name if __spec__ is not None else __name__)


def _load_tiff(path: Path) -> np.ndarray:
    try:
        import tifffile
    except ImportError as exc:
        raise ImportError("tifffile is required to read TIFF sinograms.") from exc
    return np.asarray(tifffile.imread(path), dtype=np.float32)


def load_rebinned_sinogram(path: str) -> np.ndarray:
    input_path = Path(path)
    suffix = input_path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        return _load_tiff(input_path)
    if suffix == ".npy":
        return np.asarray(np.load(input_path), dtype=np.float32)
    if suffix == ".npz":
        data = np.load(input_path)
        if len(data.files) != 1:
            raise ValueError(
                f"{input_path} contains arrays {data.files}; provide a single-array .npz."
            )
        return np.asarray(data[data.files[0]], dtype=np.float32)
    raise ValueError("Unsupported rebinned sinogram format. Use TIFF, NPY, or NPZ.")


def orient_sinogram_to_angles_u_z(sinogram: np.ndarray, order: str) -> np.ndarray:
    sino = np.asarray(sinogram, dtype=np.float32)
    if sino.ndim != 3:
        raise ValueError(f"Expected 3D rebinned sinogram, got shape {sino.shape}")
    if order == "angles_u_z":
        out = sino
    elif order == "z_angles_u":
        out = np.transpose(sino, (1, 2, 0))
    elif order == "angles_z_u":
        out = np.transpose(sino, (0, 2, 1))
    else:
        raise ValueError(f"Unknown --sinogram-order {order}")
    return np.ascontiguousarray(out, dtype=np.float32)


# def load_scan_and_geometry(args: argparse.Namespace):
#     loaded = load_reconstruction_scan(
#         args.proj_folder,
#         img_folder=args.img_folder,
#         reverse_projection_order=args.reverse_projection_order,
#     )
#     return (
#         loaded.sinogram,
#         loaded.reference_images,
#         loaded.volume_shape,
#         loaded.geometry,
#         loaded.proj_parser,
#         loaded.img_parser,
#     )


# def rebin_from_raw_projection(args: argparse.Namespace):
#     from KatNet.baseline.rebinning import rebin_helical_to_fan_beam_torch

#     sinogram, ref_imgs, volume_shape, geometry, proj_parser, img_parser = load_scan_and_geometry(args)
#     rebinned = rebin_helical_to_fan_beam_torch(
#         proj_helic=sinogram,
#         angles_count=int(geometry.angles_count),
#         angles_per_2pi=int(geometry.projections_per_2pi),
#         nu=int(geometry.detector_cols),
#         nv=int(geometry.detector_rows),
#         dsd=float(geometry.sdd),
#         dso=float(geometry.sod),
#         du=float(geometry.detector_psize_u),
#         dv=float(geometry.detector_psize_w),
#         dv_rebinned=abs(float(geometry.phantom_voxel_size_z)),
#         pitch=float(geometry.pitch_per_turn_orig),
#         z_pos=np.asarray(geometry.gantry_begin_z + geometry.gantry_movements, dtype=np.float32),
#         z_resampled=np.asarray(geometry.z_coord, dtype=np.float32),
#         u_coords=np.asarray(geometry.col_coords, dtype=np.float32),
#         v_coords=np.asarray(geometry.row_coords, dtype=np.float32),
#         detector_mode=str(geometry.detector_mode),
#         device=args.device,
#         VERBOSE=args.verbose_rebin,
#         z_batch_size = args.rebin_z_batch_size,
#         angle_batch_size = args.rebin_angle_batch_size,
#         delta_z_csv_path=Path(args.output_dir) / "rebinned_source_delta_z.csv",
#     )
#     if args.save_rebinned_tiff:
#         save_tiff(Path(args.output_dir) / "rebinned_fan_sinogram.tiff", rebinned)
#     return rebinned, ref_imgs, volume_shape, geometry, proj_parser, img_parser


def _next_power_of_two(value: int) -> int:
    return 1 << (int(value) - 1).bit_length()


def ramp_filter_curved_sinogram(
    sinogram_auz: np.ndarray,
    fan_angle_spacing: float,
    *,
    filter_name: str = "ram-lak",
    filter_scale: float = 1.0,
    cosine_preweight: bool = True,
    fan_angles: np.ndarray | None = None,
    z_chunk_size: int = 32,
) -> np.ndarray:
    """Ramp-filter a curved/equiangular fan-beam sinogram along the detector axis.

    Uses the Kak & Slaney (1988, Ch. 3.4.1) discrete equiangular ramp kernel
    ``h[0] = 1 / (4 * dgamma^2)``, ``h[k odd] = -1 / (pi * sin(k * dgamma))^2``
    combined with ``cos(alpha)`` preweighting so backprojection with
    ``0.5 * sod / (V^2 + T^2)`` recovers physical linear attenuation in
    ``mm^-1`` with zero radial distortion.

    The full array can be very large, so filtering is performed in z-chunks.
    Each chunk still filters along detector coordinate only; chunking in z does
    not change the mathematical result.
    """
    sino = np.asarray(sinogram_auz, dtype=np.float32)
    if sino.ndim != 3:
        raise ValueError(f"Expected sinogram shape (angles, u, z), got {sino.shape}")

    dgamma = float(abs(fan_angle_spacing))
    if dgamma <= 0.0:
        raise ValueError(f"fan_angle_spacing must be non-zero, got {fan_angle_spacing}")

    n_angles, n_u, n_z = sino.shape
    n_pad = _next_power_of_two(max(64, 2 * n_u))
    idx = np.arange(n_pad, dtype=np.int64)
    lags = np.where(idx <= n_pad // 2, idx, idx - n_pad)
    kernel = np.zeros(n_pad, dtype=np.float64)
    kernel[0] = 1.0 / (4.0 * dgamma * dgamma)
    odd_lags = ((np.abs(lags) % 2) == 1) & (np.abs(lags) < n_u)
    sin_lags = np.sin(lags[odd_lags].astype(np.float64) * dgamma)
    kernel[odd_lags] = -1.0 / ((np.pi * sin_lags) ** 2)
    h_freq = np.fft.rfft(kernel).real * dgamma

    freqs = np.fft.rfftfreq(n_pad, d=dgamma).astype(np.float64)
    window = build_frequency_window(filter_name, freqs).astype(np.float64)
    ramp = (
        (h_freq * window * float(filter_scale)).astype(np.float32).reshape(1, -1, 1)
    )

    cosine_weight = None
    if cosine_preweight:
        if fan_angles is None:
            raise ValueError("fan_angles are required for cosine preweighting")
        cosine_weight = np.cos(fan_angles).reshape(1, n_u, 1).astype(np.float32)

    z_chunk_size = max(1, int(z_chunk_size))
    filtered = np.empty((n_angles, n_u, n_z), dtype=np.float32)
    logger.info("Running curved fan-beam filtering")
    for z_start in tqdm(
        range(0, n_z, z_chunk_size),
        disable=not is_console_logging_enabled("INFO"),
    ):
        z_end = min(z_start + z_chunk_size, n_z)
        sino_chunk = sino[:, :, z_start:z_end]
        if cosine_weight is not None:
            sino_chunk = sino_chunk * cosine_weight

        sino_padded = np.zeros((n_angles, n_pad, z_end - z_start), dtype=np.float32)
        sino_padded[:, :n_u, :] = sino_chunk
        filtered_chunk = np.fft.irfft(
            np.fft.rfft(sino_padded, axis=1) * ramp,
            n=n_pad,
            axis=1,
        )
        filtered[:, :, z_start:z_end] = filtered_chunk[:, :n_u, :].astype(np.float32, copy=False)

    return np.ascontiguousarray(filtered, dtype=np.float32)


def _interp_sino_for_angle(
    sino_uz: torch.Tensor,
    detector_index: torch.Tensor,
) -> torch.Tensor:
    """Linear interpolation for one angle.

    ``sino_uz`` has shape ``(n_u, z_chunk)`` and ``detector_index`` has shape
    ``(ny, nx)``.  The return shape is ``(z_chunk, ny, nx)``.
    """
    n_u, z_chunk = sino_uz.shape
    flat_index = detector_index.reshape(-1)
    valid = (flat_index >= 0.0) & (flat_index <= float(n_u - 1))
    left = torch.floor(flat_index).to(torch.long).clamp(0, n_u - 1)
    right = (left + 1).clamp(0, n_u - 1)
    frac = (flat_index - left.to(flat_index.dtype)).clamp(0.0, 1.0)

    sino_zu = sino_uz.transpose(0, 1).contiguous()
    gather_left = left.view(1, -1).expand(z_chunk, -1)
    gather_right = right.view(1, -1).expand(z_chunk, -1)
    values = (
        (1.0 - frac).view(1, -1) * torch.gather(sino_zu, 1, gather_left)
        + frac.view(1, -1) * torch.gather(sino_zu, 1, gather_right)
    )
    values = values * valid.to(values.dtype).view(1, -1)
    return values


def curved_fanbeam_backprojection_torch(
    filtered_sinogram_auz: np.ndarray,
    *,
    angles: np.ndarray,
    fan_angles: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    sod: float,
    z_chunk_size: int,
    device: str,
    backprojection_weight: str,
) -> np.ndarray:
    """Backproject filtered curved-detector fan-beam data."""
    from tqdm import tqdm

    sino_np = np.asarray(filtered_sinogram_auz, dtype=np.float32)
    n_angles, n_u, n_z = sino_np.shape
    if len(angles) != n_angles:
        raise ValueError(f"angles length {len(angles)} != sinogram angle count {n_angles}")
    if len(fan_angles) != n_u:
        raise ValueError(f"fan_angles length {len(fan_angles)} != detector count {n_u}")

    dev = torch.device(device)
    sino = torch.as_tensor(sino_np, dtype=torch.float32, device=dev)
    beta = torch.as_tensor(np.asarray(angles, dtype=np.float32), device=dev)
    gamma0 = float(fan_angles[0])
    dgamma = float(np.mean(np.diff(fan_angles)))
    if dgamma == 0.0:
        raise ValueError("Detector fan-angle spacing is zero")

    y_grid, x_grid = torch.meshgrid(
        torch.as_tensor(y_coords, dtype=torch.float32, device=dev),
        torch.as_tensor(x_coords, dtype=torch.float32, device=dev),
        indexing="ij",
    )
    recon = np.empty((n_z, y_grid.shape[0], x_grid.shape[1]), dtype=np.float32)
    delta_beta = float(2.0 * np.pi / n_angles)

    for z_start in tqdm(
        range(0, n_z, z_chunk_size),
        desc="Curved fan-beam backprojection",
        disable=not is_console_logging_enabled("INFO"),
    ):
        z_end = min(z_start + z_chunk_size, n_z)
        recon_chunk = torch.zeros(
            (z_end - z_start, y_grid.shape[0], x_grid.shape[1]),
            dtype=torch.float32,
            device=dev,
        )

        for angle_idx in range(n_angles):
            lam = beta[angle_idx]
            cos_lam = torch.cos(lam)
            sin_lam = torch.sin(lam)

            source_x = float(sod) * cos_lam
            source_y = float(sod) * sin_lam

            ray_x = x_grid - source_x
            ray_y = y_grid - source_y
            central = -(ray_x * cos_lam + ray_y * sin_lam)
            transverse = -ray_x * sin_lam + ray_y * cos_lam
            gamma = torch.atan2(transverse, central)
            detector_index = (gamma - gamma0) / dgamma

            values = _interp_sino_for_angle(
                sino[angle_idx, :, z_start:z_end],
                detector_index,
            ).reshape(z_end - z_start, y_grid.shape[0], x_grid.shape[1])

            valid_forward = central > 0.0
            dist_sq = central * central + transverse * transverse
            if backprojection_weight == "distance_squared":
                weight = 0.5 * float(sod) / torch.clamp(dist_sq, min=1.0e-6)
            elif backprojection_weight == "distance":
                weight = 0.5 * float(sod) / torch.sqrt(torch.clamp(dist_sq, min=1.0e-6))
            elif backprojection_weight == "none":
                weight = torch.ones_like(central)
            else:
                raise ValueError(f"Unknown backprojection weight {backprojection_weight}")

            recon_chunk += values * (weight * valid_forward).unsqueeze(0)

        recon[z_start:z_end] = (recon_chunk * delta_beta).detach().cpu().numpy()

    return recon


def _resolve_dicom_window(args: argparse.Namespace) -> tuple[float | None, float | None]:
    if args.dicom_window is None:
        return None, None
    low, high = args.dicom_window
    if high <= low:
        raise ValueError("--dicom-window HIGH must be greater than LOW")
    return 0.5 * (float(low) + float(high)), float(high) - float(low)


def _postprocess_recon(
    recon: np.ndarray,
    geometry: SimpleNamespace,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict]:
    out = np.asarray(recon, dtype=np.float32) * float(args.recon_scale)
    out, calibration_info = apply_reconstruction_hu_calibration(out, geometry, args)
    if getattr(geometry, "flip_x_direction", False):
        out = np.flip(out, axis=2).copy()
    return out.astype(np.float32, copy=False), calibration_info


def run_curved_fanbeam_recon(
        sinogram: np.ndarray,
        geometry: SimpleNamespace,
        args: argparse.Namespace) -> Path:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.rebinned_sinogram: # reconstruct for already rebinned sinogram, skip rebinning step
        rebinned = orient_sinogram_to_angles_u_z(
            load_rebinned_sinogram(args.rebinned_sinogram),
            args.sinogram_order,
        )
        bounds = getattr(geometry, "batch_slice_bounds", None)
        if bounds is not None:
            if rebinned.shape[2] != geometry.batch_full_volume_depth:
                raise ValueError("slice_range with rebinned_sinogram requires the full-volume sinogram in the original slice order")
            rebinned = rebinned[:, :, bounds[0]:bounds[1]]
    else:
        from .rebinning import rebin_helical_to_fan_beam_torch
        rebinned = rebin_helical_to_fan_beam_torch(
            proj_helic=sinogram,
            angles_count=int(geometry.angles_count),
            angles_per_2pi=int(geometry.projections_per_2pi),
            nu=int(geometry.detector_cols),
            nv=int(geometry.detector_rows),
            dsd=float(geometry.sdd),
            dso=float(geometry.sod),
            du=float(geometry.detector_psize_u),
            dv=float(geometry.detector_psize_w),
            dv_rebinned=abs(float(geometry.phantom_voxel_size_z)),
            pitch=float(geometry.pitch_per_turn_orig),
            z_pos=np.asarray(geometry.gantry_begin_z + geometry.gantry_movements, dtype=np.float32),
            z_resampled=np.asarray(geometry.z_coord, dtype=np.float32),
            u_coords=np.asarray(geometry.col_coords, dtype=np.float32),
            v_coords=np.asarray(geometry.row_coords, dtype=np.float32),
            detector_mode=str(geometry.detector_mode),
            device=args.device,
            VERBOSE=args.verbose_rebin,
            z_batch_size = args.rebin_z_batch_size,
            angle_batch_size = args.rebin_angle_batch_size,
            delta_z_csv_path=Path(args.output_dir) / "rebinned_source_delta_z.csv",
        )
        if args.save_rebinned_tiff:
            save_tiff(Path(args.output_dir) / "rebinned_fan_sinogram.tiff", rebinned)

    angles = (
        np.asarray(geometry.source_pos[: int(geometry.projections_per_2pi)], dtype=np.float32)
        + float(geometry.lambda_0)
    )
    fan_angles = np.asarray(geometry.col_coords, dtype=np.float32)
    fan_angle_spacing = float(np.mean(np.diff(fan_angles)))

    logger.info("Rebinned fan sinogram shape (angles, u, z): %s", rebinned.shape)
    logger.info(
        "Curved fan detector angle range: %.6f to %.6f rad, spacing %.8f rad",
        float(fan_angles[0]),
        float(fan_angles[-1]),
        fan_angle_spacing,
    )
    t_filter_start = time.perf_counter()
    filtered = ramp_filter_curved_sinogram(
        rebinned,
        fan_angle_spacing,
        filter_name=args.filter_name,
        filter_scale=args.filter_scale,
        cosine_preweight=args.cosine_preweight,
        fan_angles=fan_angles,
        z_chunk_size=args.rebin_filter_z_chunk_size,
    )
    filter_elapsed = time.perf_counter() - t_filter_start

    if args.save_filtered_tiff:
        save_tiff(output_dir / "filtered_fan_sinogram.tiff", filtered)

    t_bp_start = time.perf_counter()
    recon = curved_fanbeam_backprojection_torch(
        filtered,
        angles=angles,
        fan_angles=fan_angles,
        x_coords=np.asarray(geometry.x_coord, dtype=np.float32),
        y_coords=np.asarray(geometry.y_coord, dtype=np.float32),
        sod=float(geometry.sod),
        z_chunk_size=int(args.z_chunk_size),
        device=args.device,
        backprojection_weight=args.backprojection_weight,
    )
    backprojection_elapsed = time.perf_counter() - t_bp_start

    raw_min = float(np.nanmin(recon))
    raw_max = float(np.nanmax(recon))
    recon, calibration_info = _postprocess_recon(recon, geometry, args)
    logger.info("Calibration info: %s", calibration_info)
    explicit_reconstruction_dir = getattr(args, "reconstruction_output_dir", None)
    reconstruction_dir = (
        Path(explicit_reconstruction_dir)
        if explicit_reconstruction_dir is not None
        else output_dir / args.dicom_subfolder
    )
    if args.save_dicom:
        window_center, window_width = _resolve_dicom_window(args)
        _save_dicom_volume(
            recon.astype(np.float32, copy=False),
            reconstruction_dir,
            prefix="fanfbpcurve",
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
        save_tiff(reconstruction_path, recon)
    timing_path = output_dir / "rebin_curved_fanbeam_timing.log"
    total_elapsed = filter_elapsed + backprojection_elapsed
    with timing_path.open("a", encoding="utf-8") as file:
        file.write(
            f"projection_folder={args.proj_folder}\n"
            f"image_folder={args.img_folder}\n"
            f"rebinned_shape={tuple(rebinned.shape)}\n"
            f"filter_name={args.filter_name}\n"
            f"filter_time_seconds={filter_elapsed:.3f}\n"
            f"backprojection_time_seconds={backprojection_elapsed:.3f}\n"
            f"raw_recon_min={raw_min:.6g}\n"
            f"raw_recon_max={raw_max:.6g}\n"
            f"calibration_info={calibration_info}\n"
            f"total_reconstruction_time_seconds={total_elapsed:.3f}\n"
            f"total_reconstruction_time_minutes={total_elapsed / 60.0:.3f}\n\n"
        )

    summary = {
        "algorithm": "custom curved-detector fan-beam FBP",
        "projection_folder": str(args.proj_folder),
        "image_folder": str(args.img_folder),
        "rebinned_shape_angles_u_z": list(rebinned.shape),
        "reconstruction_shape_zyx": list(recon.shape),
        "dicom_output_folder": None if not args.save_dicom else str(reconstruction_dir),
        "reconstruction_output": str(reconstruction_path),
        "fan_angle_min": float(fan_angles[0]),
        "fan_angle_max": float(fan_angles[-1]),
        "fan_angle_spacing": fan_angle_spacing,
        "sod": float(geometry.sod),
        "sdd": float(geometry.sdd),
        "filter_name": args.filter_name,
        "filter_scale": float(args.filter_scale),
        "rebin_filter_z_chunk_size": int(args.rebin_filter_z_chunk_size),
        "cosine_preweight": bool(args.cosine_preweight),
        "backprojection_weight": args.backprojection_weight,
        "recon_scale": float(args.recon_scale),
        "calibration_info": calibration_info,
        "hu_calibration": calibration_info.get("method") != "none",
        "raw_recon_min": raw_min,
        "raw_recon_max": raw_max,
        "final_recon_min": float(np.nanmin(recon)),
        "final_recon_max": float(np.nanmax(recon)),
        "filter_time_seconds": filter_elapsed,
        "backprojection_time_seconds": backprojection_elapsed,
        "total_reconstruction_time_seconds": total_elapsed,
    }
    with (output_dir / "rebin_curved_fanbeam_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    logger.info(
        "Curved fan-beam FBP time: %.3f seconds total; filter %.3f, backprojection %.3f",
        total_elapsed,
        filter_elapsed,
        backprojection_elapsed,
    )
    logger.info("Saved outputs to %s", output_dir)
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Custom curved-detector fan-beam FBP for rebinning.py outputs"
    )
    parser.add_argument("--proj-folder", required=True, help="Original projection DICOM folder")
    parser.add_argument("--img-folder", required=True, help="Vendor image DICOM folder for volume metadata")
    parser.add_argument(
        "--projection-downsample-factor", type=int, default=1,
        help="Read every Nth projection DICOM and reduce views per turn by N",
    )
    parser.add_argument(
        "--rebinned-sinogram",
        default=None,
        help=(
            "Optional precomputed rebinned fan sinogram. If omitted, this script "
            "runs rebinning.py first."
        ),
    )
    parser.add_argument(
        "--sinogram-order",
        choices=("angles_u_z", "z_angles_u", "angles_z_u"),
        default="angles_u_z",
        help="Axis order for --rebinned-sinogram. rebinning.py uses angles_u_z.",
    )
    parser.add_argument("--output-dir", default="outputs/curved_fanbeam_fbp")
    parser.add_argument("--dicom-subfolder", default="dicom")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rebin-z-batch-size", type=int, default=32)
    parser.add_argument("--rebin-angle-batch-size", type=int, default=32)
    parser.add_argument("--z-chunk-size", type=int, default=8)
    parser.add_argument("--rebin-filter-z-chunk-size", type=int, default=16)
    parser.add_argument(
        "--filter-name",
        choices=("none", "ram-lak", "shepp-logan", "cosine", "hann", "hamming"),
        default="ram-lak",
        help="Frequency window applied to the fan-beam ramp filter.",
    )
    parser.add_argument("--filter-scale", type=float, default=1.0)
    parser.add_argument("--recon-scale", type=float, default=1.0)
    parser.add_argument("--hu-factor", type=float, default=None, )
    cosine_group = parser.add_mutually_exclusive_group()
    cosine_group.add_argument(
        "--cosine-preweight",
        dest="cosine_preweight",
        action="store_true",
        default=True,
        help="Apply curved fan-beam cos(alpha) preweighting before ramp filtering (default).",
    )
    cosine_group.add_argument(
        "--no-cosine-preweight",
        dest="cosine_preweight",
        action="store_false",
        help="Disable curved fan-beam cos(alpha) preweighting.",
    )
    parser.add_argument(
        "--backprojection-weight",
        choices=("distance_squared", "distance", "none"),
        default="distance_squared",
    )
    parser.add_argument("--reverse-projection-order", action="store_true")
    parser.add_argument("--verbose-rebin", action="store_true")
    parser.add_argument("--save-rebinned-tiff", action="store_true")
    parser.add_argument("--save-filtered-tiff", action="store_true")
    parser.add_argument("--no-hu-calibration", action="store_true")
    parser.add_argument("--manual-calibration", action="store_true")
    parser.add_argument("--a", type=float, default=None, help="Manual HU slope")
    parser.add_argument("--b", type=float, default=None, help="Manual HU intercept")
    parser.add_argument("--save-dicom", action="store_true")
    parser.add_argument(
        "--dicom-window",
        nargs=2,
        type=float,
        default=(-500, 500),
        metavar=("LOW", "HIGH"),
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
        reverse_projection_order=args.reverse_projection_order,
        projection_downsample_factor=args.projection_downsample_factor,
    )

    run_curved_fanbeam_recon(loaded.sinogram, loaded.geometry, args)


if __name__ == "__main__":
    main()
