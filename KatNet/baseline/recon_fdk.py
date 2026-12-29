"""Custom GPU FDK reconstruction for helical curved-detector CT data.

Unlike ASTRA's FDK implementation, this module evaluates the reconstruction on
the coordinates produced by ``build_geometry_dict``.  The voxel spacings in x,
y, and z may therefore differ; no volume resampling or cubic-voxel substitution
is performed.

The scanner's curved detector is first rebinned to a virtual flat detector.
This changes only the detector parameterization, not the reconstruction grid.
A conventional flat-detector FDK cosine weight, ramp filter, and distance-
weighted backprojection are then applied.  For a helical acquisition, each
output slice uses a sliding full-rotation view interval centred on the source
position nearest to that slice.  This is an approximate helical FDK baseline,
not an exact inversion such as Katsevich reconstruction.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from KatNet.logging_utils import (
    add_logging_arguments,
    configure_logging_from_args,
    is_console_logging_enabled,
)

from KatNet.layers.fdk_filter_windows import build_frequency_window
from KatNet.io import (
    apply_reconstruction_hu_calibration,
    load_reconstruction_scan,
    save_tiff,
    _save_dicom_volume,
)

logger = logging.getLogger(__spec__.name if __spec__ is not None else __name__)

def _next_power_of_two(value: int) -> int:
    return 1 << max(0, int(value - 1).bit_length())


def _fractional_indices(
    query: torch.Tensor,
    coordinates: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert physical coordinates to fractional sample indices.

    ``coordinates`` may be increasing or decreasing and need not be exactly
    uniform.  The returned validity mask is false outside the sampled interval.
    """
    coordinates = coordinates.reshape(-1)
    if coordinates.numel() < 2:
        raise ValueError("At least two detector coordinates are required")

    increasing = bool((coordinates[-1] >= coordinates[0]).item())
    search_coordinates = coordinates if increasing else torch.flip(coordinates, dims=[0])
    flat_query = query.reshape(-1)

    upper = torch.searchsorted(search_coordinates, flat_query, right=True)
    lower = torch.clamp(upper - 1, 0, search_coordinates.numel() - 1)
    upper = torch.clamp(upper, 0, search_coordinates.numel() - 1)

    c0 = search_coordinates[lower]
    c1 = search_coordinates[upper]
    denominator = c1 - c0
    fraction = torch.where(
        torch.abs(denominator) > 1e-8,
        (flat_query - c0) / denominator,
        torch.zeros_like(flat_query),
    )
    index = lower.to(query.dtype) + fraction
    if not increasing:
        index = (coordinates.numel() - 1) - index

    minimum = torch.minimum(coordinates[0], coordinates[-1])
    maximum = torch.maximum(coordinates[0], coordinates[-1])
    valid = (flat_query >= minimum) & (flat_query <= maximum)
    return index.reshape(query.shape), valid.reshape(query.shape)


def build_virtual_flat_detector(
    geometry: SimpleNamespace,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the curved-to-flat sampling grid and virtual detector coordinates.

    A native cylindrical-detector ray ``(alpha, w)`` intersects a virtual flat
    detector at

        u = D tan(alpha),  v = w / cos(alpha).

    Hence the inverse sampling map is

        alpha = atan(u / D),  w = v cos(alpha).
    """
    if str(geometry.detector_mode) != "curve":
        raise ValueError(
            "The current geometry builder describes a curved detector; "
            "custom FDK currently expects detector_mode='curve'."
        )

    detector_rows = int(geometry.detector_rows)
    detector_cols = int(geometry.detector_cols)
    sdd = float(geometry.sdd)

    alpha_native = torch.as_tensor(geometry.col_coords, device=device, dtype=dtype)
    w_native = torch.as_tensor(geometry.row_coords, device=device, dtype=dtype)

    u_native = sdd * torch.tan(alpha_native)
    u_flat = torch.linspace(
        torch.min(u_native),
        torch.max(u_native),
        detector_cols,
        device=device,
        dtype=dtype,
    )
    v_flat = torch.linspace(
        torch.min(w_native),
        torch.max(w_native),
        detector_rows,
        device=device,
        dtype=dtype,
    )

    v_grid, u_grid = torch.meshgrid(v_flat, u_flat, indexing="ij")
    alpha_query = torch.atan(u_grid / sdd)
    w_query = v_grid * torch.cos(alpha_query)

    alpha_index, valid_alpha = _fractional_indices(alpha_query, alpha_native)
    w_index, valid_w = _fractional_indices(w_query, w_native)

    x_normalized = 2.0 * alpha_index / (detector_cols - 1) - 1.0
    y_normalized = 2.0 * w_index / (detector_rows - 1) - 1.0
    grid = torch.stack((x_normalized, y_normalized), dim=-1)
    valid = valid_alpha & valid_w
    return grid, valid, u_flat, v_flat


def rebin_curved_to_flat(
    projections: torch.Tensor,
    grid: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Reparameterize native curved-detector projections on a virtual plane."""
    batch = int(projections.shape[0])
    sampling_grid = grid.unsqueeze(0).expand(batch, -1, -1, -1)
    rebinned = F.grid_sample(
        projections.unsqueeze(1),
        sampling_grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[:, 0]
    return rebinned * valid.unsqueeze(0)


def build_ramp_filter_response(
    detector_cols: int,
    detector_spacing: float,
    *,
    filter_name: str,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, int, int]:
    """Construct the FFT response for a linearly convolved sampled ramp kernel."""
    if detector_cols < 2 or detector_spacing <= 0:
        raise ValueError("Invalid virtual detector sampling")

    lags = torch.arange(
        -detector_cols + 1,
        detector_cols,
        device=device,
        dtype=torch.int64,
    )
    kernel = torch.zeros(lags.numel(), device=device, dtype=dtype)
    zero = lags == 0
    odd = (torch.abs(lags) % 2) == 1
    kernel[zero] = 1.0 / (4.0 * detector_spacing * detector_spacing)
    lag_values = lags[odd].to(dtype)
    kernel[odd] = -1.0 / (
        torch.pi * torch.pi * lag_values * lag_values
        * detector_spacing * detector_spacing
    )

    full_length = detector_cols + kernel.numel() - 1
    fft_length = _next_power_of_two(full_length)
    response = torch.fft.rfft(kernel, n=fft_length)
    frequencies = torch.fft.rfftfreq(fft_length, d=detector_spacing).to(
        device=device,
        dtype=dtype,
    )
    response = response * build_frequency_window(filter_name, frequencies)
    extraction_start = detector_cols - 1
    return response, fft_length, extraction_start


def fdk_preweight_and_filter(
    flat_projections: torch.Tensor,
    u_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    sdd: float,
    filter_response: torch.Tensor,
    fft_length: int,
    extraction_start: int,
) -> torch.Tensor:
    """Apply the flat-detector FDK cosine weight and horizontal ramp filter."""
    v_grid, u_grid = torch.meshgrid(v_flat, u_flat, indexing="ij")
    preweight = float(sdd) / torch.sqrt(
        float(sdd) * float(sdd) + u_grid * u_grid + v_grid * v_grid
    )
    weighted = flat_projections * preweight.unsqueeze(0)

    spectrum = torch.fft.rfft(weighted, n=fft_length, dim=-1)
    filtered_full = torch.fft.irfft(
        spectrum * filter_response.view(1, 1, -1),
        n=fft_length,
        dim=-1,
    )
    detector_cols = int(u_flat.numel())
    detector_spacing = torch.abs(u_flat[1] - u_flat[0])
    return (
        filtered_full[
            ...,
            extraction_start : extraction_start + detector_cols,
        ]
        * detector_spacing
    )


def filter_all_projections(
    sinogram: np.ndarray,
    geometry: SimpleNamespace,
    *,
    device: torch.device,
    dtype: torch.dtype,
    filter_name: str,
    view_chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rebin, preweight, and filter all projections, returning CPU storage."""
    grid, valid, u_flat, v_flat = build_virtual_flat_detector(
        geometry,
        device=device,
        dtype=dtype,
    )
    du = float(torch.abs(u_flat[1] - u_flat[0]).item())
    response, fft_length, extraction_start = build_ramp_filter_response(
        int(geometry.detector_cols),
        du,
        filter_name=filter_name,
        device=device,
        dtype=dtype,
    )

    filtered_cpu = torch.empty(
        tuple(int(value) for value in sinogram.shape),
        dtype=dtype,
        device="cpu",
    )
    for start in tqdm(
        range(0, sinogram.shape[0], view_chunk_size),
        desc="FDK detector filtering",
        disable=not is_console_logging_enabled("INFO"),
    ):
        end = min(start + view_chunk_size, sinogram.shape[0])
        native = torch.as_tensor(
            sinogram[start:end],
            device=device,
            dtype=dtype,
        )
        flat = rebin_curved_to_flat(native, grid, valid)
        filtered = fdk_preweight_and_filter(
            flat,
            u_flat,
            v_flat,
            sdd=float(geometry.sdd),
            filter_response=response,
            fft_length=fft_length,
            extraction_start=extraction_start,
        )
        filtered_cpu[start:end].copy_(filtered.detach().cpu())
        del native, flat, filtered

    return filtered_cpu, u_flat.detach().cpu(), v_flat.detach().cpu()


def _nearest_source_indices(source_z: torch.Tensor, z_values: torch.Tensor) -> torch.Tensor:
    """Return the source-view index nearest to each requested z coordinate."""
    distances = torch.abs(source_z[:, None] - z_values[None, :])
    return torch.argmin(distances, dim=0)


def active_z_slice_indices_for_fdk(
    window_start: np.ndarray,
    window_end: np.ndarray,
    view_start: int,
    view_end: int,
) -> list[int]:
    """Return slice indices whose ``[window_start, window_end)`` overlaps ``[view_start, view_end)``."""
    v_start = int(view_start)
    v_end = int(view_end)
    return [
        int(j)
        for j in range(int(len(window_start)))
        if int(window_start[j]) < v_end and int(window_end[j]) > v_start
    ]


def backproject_helical_fdk(
    filtered_cpu: torch.Tensor,
    u_flat_cpu: torch.Tensor,
    v_flat_cpu: torch.Tensor,
    geometry: SimpleNamespace,
    *,
    device: torch.device,
    dtype: torch.dtype,
    z_chunk_size: int,
    view_chunk_size: int,
    accelerated: bool = False,
) -> torch.Tensor:
    """FDK backprojection on the native, potentially anisotropic voxel grid.

    When ``accelerated=True``, skips slices whose sliding 360-degree view
    window does not intersect the active view subchunk, hoists z-independent
    transverse detector coordinates, and uses zero-copy detector sampling.
    Unsupported or non-finite configurations fall back explicitly to the
    standard unpruned loop.
    """
    if not isinstance(accelerated, bool):
        raise TypeError("accelerated must be true or false")
    x = torch.as_tensor(geometry.x_coord, device=device, dtype=dtype)
    y = torch.as_tensor(geometry.y_coord, device=device, dtype=dtype)
    z_all = torch.as_tensor(geometry.z_coord, device=device, dtype=dtype)
    H, W = int(y.numel()), int(x.numel())
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    xx = xx.view(1, 1, H, W)
    yy = yy.view(1, 1, H, W)

    source_angles = torch.as_tensor(
        np.asarray(geometry.source_pos) + float(geometry.lambda_0),
        device=device,
        dtype=dtype,
    )
    source_z = torch.as_tensor(
        np.asarray(geometry.gantry_movements) + float(geometry.gantry_begin_z),
        device=device,
        dtype=dtype,
    )
    u_flat = u_flat_cpu.to(device=device, dtype=dtype)
    v_flat = v_flat_cpu.to(device=device, dtype=dtype)
    du = float(torch.abs(u_flat[1] - u_flat[0]).item())
    dv = float(torch.abs(v_flat[1] - v_flat[0]).item())
    u0 = float(u_flat[0].item())
    v0 = float(v_flat[0].item())

    total_views = int(filtered_cpu.shape[0])
    views_per_turn = min(int(geometry.projections_per_2pi), total_views)
    half_before = views_per_turn // 2
    max_window_start = max(0, total_views - views_per_turn)
    delta_angle = abs(float(geometry.delta_s))
    sod = float(geometry.sod)
    sdd = float(geometry.sdd)
    n_cols = int(geometry.detector_cols)
    n_rows = int(geometry.detector_rows)

    use_accelerated = accelerated
    if use_accelerated:
        finite_ok = (
            bool(torch.isfinite(source_z).all())
            and bool(torch.isfinite(source_angles).all())
            and bool(torch.isfinite(x).all())
            and bool(torch.isfinite(y).all())
            and bool(torch.isfinite(z_all).all())
            and bool(torch.isfinite(u_flat).all())
            and bool(torch.isfinite(v_flat).all())
            and math.isfinite(sod)
            and sod > 0.0
            and math.isfinite(sdd)
            and sdd > 0.0
            and math.isfinite(du)
            and du > 0.0
            and math.isfinite(dv)
            and dv > 0.0
            and math.isfinite(delta_angle)
            and delta_angle > 0.0
            and n_cols >= 2
            and n_rows >= 2
        )
        strictly_inside_orbit = False
        if finite_ok and x.numel() > 0 and y.numel() > 0:
            r_max = math.sqrt(float((x * x).max().item() + (y * y).max().item()))
            sod_guard = 4.0 * float(np.spacing(np.float32(max(sod, 1.0))))
            strictly_inside_orbit = math.isfinite(r_max) and (r_max < sod - sod_guard)
        elif finite_ok:
            strictly_inside_orbit = True
        if not (finite_ok and strictly_inside_orbit):
            logger.info(
                "Opt-in helical FDK acceleration requires finite geometry, positive "
                "angular step, voxels strictly inside the source orbit, and at least "
                "2 detector rows/columns; falling back to standard backprojection"
            )
            use_accelerated = False

    reconstruction = torch.zeros(
        (z_all.numel(), H, W),
        device="cpu",
        dtype=dtype,
    )

    for z_start in tqdm(
        range(0, z_all.numel(), z_chunk_size),
        desc="FDK backprojection",
        disable=not is_console_logging_enabled("INFO"),
    ):
        z_end = min(z_start + z_chunk_size, z_all.numel())
        z_values = z_all[z_start:z_end]
        Bz = int(z_values.numel())
        nearest = _nearest_source_indices(source_z, z_values)
        window_start = torch.clamp(nearest - half_before, min=0, max=max_window_start)
        window_end = window_start + views_per_turn
        if not use_accelerated:
            first_view = int(torch.min(window_start).item())
            last_view = int(torch.max(window_end).item())

            z_grid = z_values.view(1, -1, 1, 1)
            chunk_reconstruction = torch.zeros(
                (Bz, H, W),
                device=device,
                dtype=dtype,
            )

            for view_start in range(first_view, last_view, view_chunk_size):
                view_end = min(view_start + view_chunk_size, last_view)
                view_indices = torch.arange(
                    view_start,
                    view_end,
                    device=device,
                    dtype=torch.int64,
                )
                angles = source_angles[view_start:view_end]
                cos_angle = torch.cos(angles).view(-1, 1, 1, 1)
                sin_angle = torch.sin(angles).view(-1, 1, 1, 1)
                z_source = source_z[view_start:view_end].view(-1, 1, 1, 1)

                denominator = sod - xx * cos_angle - yy * sin_angle
                transverse = -xx * sin_angle + yy * cos_angle
                u_star = (sdd * transverse / denominator).expand(
                    -1,
                    Bz,
                    -1,
                    -1,
                )
                v_star = sdd * (z_grid - z_source) / denominator

                u_index = (u_star - u0) / du
                v_index = (v_star - v0) / dv
                valid_detector = (
                    (denominator > 0)
                    & (u_index >= 0)
                    & (u_index <= n_cols - 1)
                    & (v_index >= 0)
                    & (v_index <= n_rows - 1)
                )

                u_normalized = 2.0 * u_index / (n_cols - 1) - 1.0
                v_normalized = 2.0 * v_index / (n_rows - 1) - 1.0
                grid = torch.stack(
                    (
                        u_normalized.reshape(-1, H, W),
                        v_normalized.reshape(-1, H, W),
                    ),
                    dim=-1,
                )

                detector = filtered_cpu[view_start:view_end].to(
                    device=device,
                    dtype=dtype,
                )
                detector = detector[:, None, :, :].expand(
                    -1,
                    Bz,
                    -1,
                    -1,
                )
                detector = detector.reshape(
                    -1,
                    1,
                    n_rows,
                    n_cols,
                )
                sampled = F.grid_sample(
                    detector,
                    grid,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                ).reshape(view_end - view_start, Bz, H, W)

                view_window = (
                    (view_indices[:, None] >= window_start[None, :])
                    & (view_indices[:, None] < window_end[None, :])
                ).view(
                    view_end - view_start,
                    Bz,
                    1,
                    1,
                )
                # Virtual flat detector sits at distance sdd (magnified by sdd / sod
                # relative to the isocenter plane), so the 360-deg FDK weight carries
                # 0.5 * sod * sdd / V^2 rather than sdd^2 / V^2.
                contribution = (
                    sampled
                    * (0.5 * sod * sdd) / (denominator * denominator)
                    * valid_detector
                    * view_window
                )
                chunk_reconstruction += contribution.sum(dim=0) * delta_angle
                del detector, sampled, contribution, grid

            reconstruction[z_start:z_end].copy_(chunk_reconstruction.detach().cpu())
            continue

        ws_cpu = window_start.detach().cpu().numpy()
        we_cpu = window_end.detach().cpu().numpy()
        first_view = int(np.min(ws_cpu))
        last_view = int(np.max(we_cpu))
        chunk_reconstruction = torch.zeros((Bz, H, W), device=device, dtype=dtype)

        for view_start in range(first_view, last_view, view_chunk_size):
            view_end = min(view_start + view_chunk_size, last_view)
            Bv = view_end - view_start
            active_js = active_z_slice_indices_for_fdk(ws_cpu, we_cpu, view_start, view_end)
            if not active_js:
                continue

            is_contig = active_js == list(range(active_js[0], active_js[-1] + 1))
            if is_contig:
                j0, j1 = active_js[0], active_js[-1] + 1
                z_sub = z_values[j0:j1]
                ws_sub = window_start[j0:j1]
                we_sub = window_end[j0:j1]
            else:
                idx_t = torch.tensor(active_js, device=device, dtype=torch.long)
                z_sub = z_values.index_select(0, idx_t)
                ws_sub = window_start.index_select(0, idx_t)
                we_sub = window_end.index_select(0, idx_t)
            Bz_act = int(z_sub.numel())

            view_indices = torch.arange(view_start, view_end, device=device, dtype=torch.int64)
            angles = source_angles[view_start:view_end]
            cos_angle = torch.cos(angles).view(-1, 1, 1, 1)
            sin_angle = torch.sin(angles).view(-1, 1, 1, 1)
            z_source = source_z[view_start:view_end].view(-1, 1, 1, 1)

            denominator = sod - xx * cos_angle - yy * sin_angle
            transverse = -xx * sin_angle + yy * cos_angle
            u_star_2d = sdd * transverse / denominator
            u_index_2d = (u_star_2d - u0) / du
            valid_u_2d = (denominator > 0) & (u_index_2d >= 0) & (u_index_2d <= n_cols - 1)
            u_norm = (2.0 * u_index_2d / (n_cols - 1) - 1.0).expand(Bv, Bz_act, H, W)

            z_grid = z_sub.view(1, Bz_act, 1, 1)
            v_star = sdd * (z_grid - z_source) / denominator
            v_index = (v_star - v0) / dv
            valid_detector = valid_u_2d & (v_index >= 0) & (v_index <= n_rows - 1)
            v_norm = 2.0 * v_index / (n_rows - 1) - 1.0

            grid = torch.stack((u_norm, v_norm), dim=-1).reshape(Bv, Bz_act * H, W, 2)
            det = filtered_cpu[view_start:view_end].to(device=device, dtype=dtype).unsqueeze(1)
            sampled = F.grid_sample(
                det,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).reshape(Bv, Bz_act, H, W)

            view_window = (
                (view_indices[:, None] >= ws_sub[None, :])
                & (view_indices[:, None] < we_sub[None, :])
            ).view(Bv, Bz_act, 1, 1)

            denom_sq = denominator * denominator
            contribution = sampled * (0.5 * sod * sdd) / denom_sq * valid_detector * view_window
            accum = contribution.sum(dim=0) * delta_angle
            if is_contig:
                chunk_reconstruction[j0:j1] += accum.detach()
            else:
                chunk_reconstruction.index_add_(0, idx_t, accum.detach())
            del det, sampled, contribution, grid

        reconstruction[z_start:z_end].copy_(chunk_reconstruction.detach().cpu())

    return reconstruction


def run_custom_fdk(
        sinogram: np.ndarray,
        volume_shape: tuple[int, int, int],
        geometry: SimpleNamespace,
        args: argparse.Namespace) -> Path:
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA was requested but no CUDA device is available")
    device = torch.device(args.device)
    dtype = torch.float32

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.perf_counter()
    filtered_cpu, u_flat, v_flat = filter_all_projections(
        sinogram,
        geometry,
        device=device,
        dtype=dtype,
        filter_name=args.filter_name,
        view_chunk_size=args.fdk_filter_view_chunk_size,
    )
    filter_seconds = time.perf_counter() - start_time

    accelerated = bool(getattr(args, "accelerated", False))
    backprojection_start = time.perf_counter()
    reconstruction = backproject_helical_fdk(
        filtered_cpu,
        u_flat,
        v_flat,
        geometry,
        device=device,
        dtype=dtype,
        z_chunk_size=args.z_chunk_size,
        view_chunk_size=args.fdk_backproject_view_chunk_size,
        accelerated=accelerated,
    ).numpy()
    backprojection_seconds = time.perf_counter() - backprojection_start

    if tuple(reconstruction.shape) != tuple(volume_shape):
        logger.warning(
            "FDK output shape %s differs from requested shape %s",
            reconstruction.shape,
            volume_shape,
        )
    if getattr(geometry, "flip_x_direction", False):
        reconstruction = np.flip(reconstruction, axis=2).copy()

    raw_min = float(np.nanmin(reconstruction))
    raw_max = float(np.nanmax(reconstruction))
    reconstruction, calibration_info = apply_reconstruction_hu_calibration(
        reconstruction, geometry, args
    )
    logger.info("Calibration info: %s", calibration_info)

    explicit_reconstruction_dir = getattr(args, "reconstruction_output_dir", None)
    reconstruction_dir = (
        Path(explicit_reconstruction_dir)
        if explicit_reconstruction_dir is not None
        else output_dir / args.dicom_subfolder
    )
    if args.save_dicom:
        _save_dicom_volume(
            reconstruction.astype(np.float32, copy=False),
            reconstruction_dir,
            prefix="fdk",
        )
        reconstruction_path = reconstruction_dir
    else:
        if explicit_reconstruction_dir is None:
            reconstruction_path = output_dir / f"{args.dicom_subfolder}.tiff"
        else:
            reconstruction_dir.mkdir(parents=True, exist_ok=True)
            reconstruction_path = reconstruction_dir / "reconstruction.tiff"
        save_tiff(reconstruction_path, reconstruction)

    timing_path = output_dir / "fdk_timing.log"
    with timing_path.open("a", encoding="utf-8") as file:
        file.write(
            f"projection_folder={args.proj_folder}\n"
            f"image_folder={args.img_folder}\n"
            f"filter_name={args.filter_name}\n"
            f"filter_time_seconds={filter_seconds:.3f}\n"
            f"backprojection_time_seconds={backprojection_seconds:.3f}\n"
            f"raw_recon_min={raw_min:.6g}\n"
            f"raw_recon_max={raw_max:.6g}\n"
            f"total_reconstruction_time_seconds={filter_seconds + backprojection_seconds:.3f}\n"
            f"total_reconstruction_time_minutes={(filter_seconds + backprojection_seconds) / 60.0:.3f}\n\n"
        )

    summary = {
        "algorithm": "custom helical FDK with curved-to-flat detector rebinning",
        "approximate_helical_method": True,
        "volume_resampled": False,
        "projection_folder": str(args.proj_folder),
        "image_folder": str(args.img_folder) if args.img_folder else None,
        "projection_shape_vrc": list(sinogram.shape),
        "reconstruction_shape_zyx": list(reconstruction.shape),
        "voxel_spacing_xyz": [
            float(abs(geometry.x_coord[1] - geometry.x_coord[0])),
            float(abs(geometry.y_coord[1] - geometry.y_coord[0])),
            (float(abs(geometry.z_coord[1] - geometry.z_coord[0]))
             if len(geometry.z_coord) > 1 else float(abs(geometry.phantom_voxel_size_z))),
        ],
        "filter": args.filter_name,
        "accelerated": accelerated,
        "views_per_turn": int(geometry.projections_per_2pi),
        "raw_reconstruction_min": raw_min,
        "raw_reconstruction_max": raw_max,
        "final_reconstruction_min": float(np.nanmin(reconstruction)),
        "final_reconstruction_max": float(np.nanmax(reconstruction)),
        "reconstruction_output": str(reconstruction_path),
        "filter_seconds": filter_seconds,
        "backprojection_seconds": backprojection_seconds,
        "total_seconds": filter_seconds + backprojection_seconds,
        "calibration_info": calibration_info,
        "hu_calibration": calibration_info["method"] != "none",
    }
    with (output_dir / "fdk_summary.json").open("a", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    logger.info(
        "Custom FDK completed in %.3f s (filter %.3f s, backprojection %.3f s)",
        filter_seconds + backprojection_seconds,
        filter_seconds,
        backprojection_seconds,
    )
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Custom helical FDK on the anisotropic volume grid from "
            "build_geometry_dict; no volume resampling is performed."
        )
    )
    parser.add_argument("--proj-folder", required=True)
    parser.add_argument("--img-folder", default=None)
    parser.add_argument(
        "--projection-downsample-factor", type=int, default=1,
        help="Read every Nth projection DICOM and reduce views per turn by N",
    )
    parser.add_argument("--output-dir", default="outputs/custom_fdk")
    parser.add_argument("--dicom-subfolder", default="dicom")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--filter-name",
        choices=("none", "ram-lak", "shepp-logan", "cosine", "hann", "hamming"),
        default="ram-lak",
    )
    parser.add_argument("--fdk-filter-view-chunk-size", type=int, default=64)
    parser.add_argument("--fdk-backproject-view-chunk-size", type=int, default=8)
    parser.add_argument("--z-chunk-size", type=int, default=4)
    parser.add_argument(
        "--accelerated",
        action="store_true",
        help=(
            "Enable opt-in exact active-slice skipping and z-invariant "
            "transverse hoisting during helical FDK backprojection"
        ),
    )
    parser.add_argument("--no-hu-calibration", action="store_true")
    parser.add_argument("--manual-calibration", action="store_true")
    parser.add_argument("--a", type=float, default=None, help="Manual HU slope")
    parser.add_argument("--b", type=float, default=None, help="Manual HU intercept")
    parser.add_argument("--hu-factor", type=float, default=None)
    parser.add_argument("--save-dicom", action="store_true")
    parser.add_argument("--if-reverse-projection-order", action="store_true")

    parser.add_argument("--image-shape", nargs=3, type=int, metavar=("Z", "Y", "X"))
    parser.add_argument(
        "--image-position-first",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument(
        "--image-position-last",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument("--z-pixel-spacing", type=float)
    parser.add_argument("--table-height", type=float)
    parser.add_argument(
        "--reconstruction-target-center",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument(
        "--pixel-spacing",
        nargs=2,
        type=float,
        metavar=("ROW_MM", "COL_MM"),
    )
    add_logging_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_path = configure_logging_from_args(
        args,
        default_log_file=Path(args.output_dir) / "katnet.log",
    )
    if log_path is not None:
        logger.info("Diagnostic log: %s", log_path)
    loaded = load_reconstruction_scan(
            args.proj_folder,
            img_folder=args.img_folder,
            reverse_projection_order=args.if_reverse_projection_order,
            projection_downsample_factor=args.projection_downsample_factor,
            image_shape=args.image_shape,
            image_position_first=args.image_position_first,
            image_position_last=args.image_position_last,
            z_pixel_spacing=args.z_pixel_spacing,
            table_height=args.table_height,
            reconstruction_target_center=args.reconstruction_target_center,
            pixel_spacing=args.pixel_spacing,
        )
    run_custom_fdk(sinogram=loaded.sinogram, volume_shape=loaded.volume_shape, geometry=loaded.geometry, args=args)

if __name__ == "__main__":
    main()
