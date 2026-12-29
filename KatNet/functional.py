"""Differentiable Katsevich helical cone-beam reconstruction on diffct v2 frames."""

from __future__ import annotations

import logging
import math

import torch

from .core.backprojection import katsevich_backproject
from .core.filtering import (
    SlidingFilteredCache,
    cf1_derivative_curve,
    cf1_derivative_flat,
    cf345_filter,
)
from .core.plan import KatsevichPlan
from .trajectory import extract_helix_geometry

logger = logging.getLogger(__name__)


def katsevich(
    sinogram,
    trajectory,
    volume_shape,
    angles=None,
    *,
    detector_spacing=1.0,
    voxel_spacing=1.0,
    isocenter=None,
    detector_surface=None,
    detector="auto",
    pitch=None,
    window="shepp-logan",
    lambda_range="pi_line",
    td_smoothing=0.6,
    water_attenuation=None,
    z_chunk_size=1,
    cf_batch_size=256,
    cf5_col_chunk=128,
    backproject_chunk_size=4,
    psi_samples=None,
    interp_mode="bilinear",
    accelerated=False,
    device=None,
    dtype=None,
) -> torch.Tensor:
    """Exact filtered-backprojection reconstruction of a helical cone-beam scan.

    Returns a ``(D, H, W)`` volume with ``out[d, h, w] = f(x_w, y_h, z_d)``,
    differentiable with respect to ``sinogram`` and any callable ``window``.
    Set ``accelerated=True`` to opt into exact active-slice skipping,
    z-invariant transverse hoisting, and the high-precision PI-line angular
    step when ``lambda_range='pi_line'``.
    """
    if not isinstance(accelerated, bool):
        raise TypeError("accelerated must be true or false")
    dev = torch.device(sinogram.device if device is None else device)
    sinogram_t = torch.as_tensor(sinogram).to(device=dev)
    out_dtype = torch.float32 if dtype is None else dtype
    if sinogram_t.ndim != 3:
        raise ValueError("sinogram must be (views, U, V)")
    n_views, n_u, n_v = sinogram_t.shape
    D, H, W = (int(s) for s in volume_shape)
    if min(D, H, W) <= 0:
        raise ValueError(f"volume_shape must be positive, got {(D, H, W)}")
    if isinstance(voxel_spacing, (int, float)):
        dz = dy = dx = float(voxel_spacing)
    else:
        dz, dy, dx = (float(s) for s in voxel_spacing)
    if not (min(dz, dy, dx) > 0.0 and all(math.isfinite(v) for v in (dz, dy, dx))):
        raise ValueError("voxel_spacing must be finite and positive")
    center = (
        torch.zeros(3, dtype=torch.float64)
        if isocenter is None
        else torch.as_tensor(isocenter, dtype=torch.float64).reshape(3)
    )

    geom = extract_helix_geometry(
        trajectory,
        (n_u, n_v),
        detector_spacing=detector_spacing,
        detector_surface=detector_surface,
        detector=detector,
        angles=angles,
        pitch=pitch,
    )
    if geom.view_angles.shape[0] != n_views:
        raise ValueError("trajectory view count must match the sinogram")

    # Canonicalize stored detector axes to (views, rows, cols) with increasing axes.
    data = sinogram_t.transpose(1, 2).to(dtype=out_dtype)
    if geom.flip_u:
        data = torch.flip(data, dims=[2])
    if geom.flip_v:
        data = torch.flip(data, dims=[1])

    plan = KatsevichPlan.from_geometry(
        detector_mode=geom.detector_mode,
        col_coords=geom.col_coords,
        row_coords=geom.row_coords,
        detector_psize_u=geom.detector_psize_u,
        detector_psize_w=geom.detector_psize_w,
        sod=geom.sod,
        sdd=geom.sdd,
        pitch_per_turn=geom.pitch_per_turn,
        psi_samples=psi_samples,
        window=window,
        td_smoothing=td_smoothing,
        build_td=(lambda_range == "td_window"),
        device=dev,
        dtype=out_dtype,
    )

    window_callable = window if callable(window) else None
    filter_name = "none" if window_callable is not None else str(window)

    def filter_projection_batch(batch_start: int, batch_end: int) -> torch.Tensor:
        input_end = min(batch_end + 1, n_views)
        batch = data[batch_start:input_end]
        if plan.detector_mode == "flat":
            g1 = cf1_derivative_flat(
                batch,
                delta_s=geom.delta_s,
                detector_psize_u=plan.detector_psize_u,
                detector_psize_w=plan.detector_psize_w,
                col_coords=plan.col_coords,
                row_coords=plan.row_coords,
                sdd=plan.sdd,
            )
        else:
            g1 = cf1_derivative_curve(
                batch,
                delta_s=geom.delta_s,
                detector_psize_u=plan.detector_psize_u,
                row_coords=plan.cf1_row_coords,
                sdd=plan.sdd,
            )
        filtered = cf345_filter(
            g1,
            plan=plan,
            filter_name=filter_name,
            window=window_callable,
            cf5_col_chunk=int(cf5_col_chunk),
            interp_mode=interp_mode,
        )
        return filtered[: batch_end - batch_start]

    def filter_projection_range(start: int, end: int) -> torch.Tensor:
        pieces = []
        step = max(1, int(cf_batch_size))
        for batch_start in range(int(start), int(end), step):
            batch_end = min(batch_start + step, int(end))
            pieces.append(filter_projection_batch(batch_start, batch_end))
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)

    cached_provider = SlidingFilteredCache(filter_projection_range)

    # Canonical (D, H, W) reconstruction grid: x along W, y along H, z along D.
    x = (torch.arange(W, device=dev, dtype=out_dtype) + 0.5 - W / 2.0) * dx + center[0].to(out_dtype)
    y = (torch.arange(H, device=dev, dtype=out_dtype) + 0.5 - H / 2.0) * dy + center[1].to(out_dtype)
    z_all = (torch.arange(D, device=dev, dtype=out_dtype) + 0.5 - D / 2.0) * dz + center[2].to(out_dtype)
    x_grid, y_grid = torch.meshgrid(x, y, indexing="xy")  # (H, W)
    x_vox = x_grid.view(1, 1, H, W)
    y_vox = y_grid.view(1, 1, H, W)

    z_chunks: list[torch.Tensor] = []
    z_step = max(1, int(z_chunk_size))
    for z_start in range(0, D, z_step):
        z_end = min(z_start + z_step, D)
        f_chunk = katsevich_backproject(
            g_filtered=None,
            view_angles=geom.view_angles,
            source_z=geom.source_z,
            z_offset=geom.z_offset,
            delta_s=geom.delta_s,
            lambda_0=geom.lambda_0,
            pitch_per_turn_orig=geom.pitch_per_turn,
            sod=plan.sod,
            sdd=plan.sdd,
            detector_mode=plan.detector_mode,
            detector_psize_u=plan.detector_psize_u,
            detector_psize_w=plan.detector_psize_w,
            detector_cols=plan.detector_cols,
            detector_rows=plan.detector_rows,
            col_coords=plan.col_coords,
            row_coords=plan.row_coords,
            x=x,
            y=y,
            z_chunk=z_all[z_start:z_end],
            x_vox=x_vox,
            y_vox=y_vox,
            dx=dx,
            dy=dy,
            td_mask=plan.td_mask,
            device=dev,
            dtype=out_dtype,
            lambda_range_method=lambda_range,
            backproject_lambda_chunk_size=backproject_chunk_size,
            g_filtered_provider=cached_provider,
            interp_mode=interp_mode,
            accelerated=accelerated,
        )
        z_chunks.append(f_chunk)

    recon = z_chunks[0] if len(z_chunks) == 1 else torch.cat(z_chunks, dim=0)
    if water_attenuation is not None:
        mu_w = float(water_attenuation)
        if not math.isfinite(mu_w) or mu_w == 0.0:
            raise ValueError("water_attenuation must be finite and nonzero")
        recon = 1000.0 * (recon - mu_w) / mu_w
    return recon.contiguous()


__all__ = ["katsevich"]
