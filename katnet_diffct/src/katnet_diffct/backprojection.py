"""Katsevich backprojection over the PI-line interval.

Canonical shapes throughout this module:
- Filtered sinogram: ``(views, rows, cols)``
- Voxel coordinate grids ``x_vox``, ``y_vox``: ``(1, 1, H, W)`` from
  ``torch.meshgrid(x, y, indexing="xy")``
- Returned slice chunk: ``(Bz, H, W)`` where ``out[d, h, w] = f(x_w, y_h, z_d)``

``katsevich_backproject`` accepts an optional ``backproject_fn`` seam so a
compiled CUDA kernel can drop in without touching orchestration or filtering.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from .pi_line import (
    estimate_lambda_range,
    find_lambda_range_by_approximate_pi_line,
    find_lambda_range_by_pi_line,
)
from .plan import as_1d_tensor

logger = logging.getLogger(__name__)


def backproject_chunk(
    g6_subchunk: torch.Tensor,
    delta_s: float,
    index_theta_subchunk: torch.Tensor,
    x_vox: torch.Tensor,
    y_vox: torch.Tensor,
    z_chunk: torch.Tensor,
    cos_phi: torch.Tensor,
    sin_phi: torch.Tensor,
    z_pos: torch.Tensor,
    detector_mode: str,
    detector_psize_u: float,
    detector_psize_w: float,
    detector_cols: int,
    detector_rows: int,
    sod: float,
    sdd: float,
    col_coords,
    row_coords,
    device: torch.device,
    dtype: torch.dtype,
    interp_mode: str = "bilinear",
) -> torch.Tensor:
    """Backproject one lambda subchunk of filtered detector data.

    Returns ``(Bz, H, W)`` where ``H = x_vox.shape[2]`` and ``W = x_vox.shape[3]``.
    Rays landing outside the physical detector ``[0, cols-1] x [0, rows-1]``
    contribute strictly zero rather than clamping to boundary pixels.
    """
    if interp_mode not in {"bilinear", "bicubic"}:
        raise ValueError(f"interp_mode must be 'bilinear' or 'bicubic', got {interp_mode!r}")
    B_lambda = int(g6_subchunk.shape[0])
    Bz = int(z_chunk.numel())
    H = int(x_vox.shape[2])
    W = int(x_vox.shape[3])

    index_theta_local = index_theta_subchunk.permute(0, 3, 1, 2).to(device=device, dtype=dtype)
    cos_phi = cos_phi.to(device=device, dtype=dtype)
    sin_phi = sin_phi.to(device=device, dtype=dtype)
    z_pos = z_pos.to(device=device, dtype=dtype)
    z_vox = z_chunk.view(1, Bz, 1, 1).to(device=device, dtype=dtype)

    R0 = float(sod)
    D = float(sdd)

    v_star = (R0 - x_vox * cos_phi - y_vox * sin_phi).expand(-1, Bz, -1, -1)
    if detector_mode == "flat":
        alpha_star = (D / v_star) * (-x_vox * sin_phi + y_vox * cos_phi)
        w_star = (D / v_star) * (z_vox - z_pos)
    elif detector_mode == "curve":
        alpha_star = torch.atan((-x_vox * sin_phi + y_vox * cos_phi) / v_star)
        w_star = (D / v_star) * torch.cos(alpha_star) * (z_vox - z_pos)
    else:
        raise ValueError(f"Unsupported detector_mode: {detector_mode}")

    col_t = as_1d_tensor(col_coords, device=device, dtype=dtype)
    row_t = as_1d_tensor(row_coords, device=device, dtype=dtype)

    alpha_idx = (alpha_star - col_t[0]) / float(detector_psize_u)
    w_idx = (w_star - row_t[0]) / float(detector_psize_w)

    valid = (
        (v_star > 0.0)
        & (alpha_idx >= 0.0)
        & (alpha_idx <= float(detector_cols - 1))
        & (w_idx >= 0.0)
        & (w_idx <= float(detector_rows - 1))
    )

    alpha_norm = 2.0 * alpha_idx / max(detector_cols - 1, 1) - 1.0
    w_norm = 2.0 * w_idx / max(detector_rows - 1, 1) - 1.0
    grid = torch.stack(
        (alpha_norm.reshape(B_lambda * Bz, H, W), w_norm.reshape(B_lambda * Bz, H, W)),
        dim=-1,
    )

    det = (
        g6_subchunk[:, None, None, :, :]
        .expand(B_lambda, Bz, 1, detector_rows, detector_cols)
        .reshape(B_lambda * Bz, 1, detector_rows, detector_cols)
    )
    sampled = F.grid_sample(
        det, grid, mode=interp_mode, padding_mode="zeros", align_corners=True
    ).reshape(B_lambda, Bz, H, W)

    # Zero out-of-detector rays strictly (no border smear, no half-pixel outside ramp).
    sampled = torch.where(valid, sampled / v_star, torch.zeros_like(sampled))
    weighted = sampled * (index_theta_local * (abs(float(delta_s)) / (2.0 * torch.pi)))
    return weighted.sum(dim=0)


def katsevich_backproject(
    g_filtered: Optional[torch.Tensor],
    *,
    view_angles: torch.Tensor,
    source_z: torch.Tensor,
    z_offset: float | torch.Tensor = 0.0,
    delta_s: float,
    lambda_0: float,
    pitch_per_turn_orig: float,
    sod: float,
    sdd: float,
    detector_mode: str,
    detector_psize_u: float,
    detector_psize_w: float,
    detector_cols: int,
    detector_rows: int,
    col_coords,
    row_coords,
    x,
    y,
    z_chunk,
    x_vox,
    y_vox,
    dx: float,
    dy: float,
    td_mask=None,
    device=None,
    dtype: torch.dtype = torch.float32,
    lambda_range_method: str = "pi_line",
    backproject_lambda_chunk_size: int = 8,
    g_filtered_provider=None,
    backproject_fn: Callable = backproject_chunk,
    interp_mode: str = "bilinear",
) -> torch.Tensor:
    """Backproject one ``z`` chunk; returns ``(Bz, H, W)``.

    Filtered view ``k`` is placed at the CF1 half-step midpoint: transverse
    angle ``view_angles[k] + 0.5 * delta_s`` and source height
    ``source_z[k] + (pitch_per_turn_orig / (2*pi)) * (0.5 * delta_s)``.
    """
    if interp_mode not in {"bilinear", "bicubic"}:
        raise ValueError(f"interp_mode must be 'bilinear' or 'bicubic', got {interp_mode!r}")
    dev = torch.device(device) if device is not None else x_vox.device
    # A tensor z_offset (rigid axial translation delta_z) keeps its autograd edge.
    z_off = z_offset if isinstance(z_offset, torch.Tensor) else float(z_offset)
    z_pos_source = torch.as_tensor(source_z - z_off, device=dev, dtype=dtype)
    z_pos_filtered = z_pos_source + (float(pitch_per_turn_orig) / (2.0 * torch.pi)) * (
        0.5 * float(delta_s)
    )
    if isinstance(z_off, torch.Tensor):
        z_off = z_off.to(device=dev, dtype=dtype)
    z_chunk_t = (torch.as_tensor(z_chunk, device=dev, dtype=dtype) - z_off)
    lambdas_t = torch.as_tensor(view_angles - float(lambda_0), device=dev, dtype=dtype)
    phi_all = float(lambda_0) + lambdas_t + 0.5 * float(delta_s)
    cos_all = torch.cos(phi_all)
    sin_all = torch.sin(phi_all)

    total_projs = int(lambdas_t.numel())
    H = int(x_vox.shape[2])
    W = int(x_vox.shape[3])
    Bz = int(z_chunk_t.numel())

    logger.debug(
        "Processing z range: %.2f to %.2f",
        float(z_chunk_t.min().item()),
        float(z_chunk_t.max().item()),
    )

    if lambda_range_method == "pi_line":
        # Align PI-line integration sample centres with phi_all (view_angles + 0.5*delta_s).
        lambda_start_idx, lambda_end_idx, index_theta = find_lambda_range_by_pi_line(
            x=x,
            y=y,
            z=z_chunk_t,
            h=float(pitch_per_turn_orig) / (2.0 * torch.pi * float(sod)),
            R=float(sod),
            delta_s=float(delta_s),
            lambda_0=float(lambda_0),
            theta_all=phi_all,
            total_projs=total_projs,
            margin=1,
        )
    elif lambda_range_method == "approx_pi_line":
        theta_filtered = lambdas_t + 0.5 * float(delta_s)
        lambda_start_idx, lambda_end_idx, index_theta = find_lambda_range_by_approximate_pi_line(
            x=x,
            y=y,
            z=z_chunk_t,
            delta_s=float(delta_s),
            lambda_0=float(lambda_0),
            theta_all=theta_filtered,
            z_pos_source=z_pos_filtered,
            total_projs=total_projs,
            R0=float(sod),
            D=float(sdd),
            pitch_per_turn=float(pitch_per_turn_orig),
        )
    elif lambda_range_method == "td_window":
        if td_mask is None:
            raise ValueError("td_mask is required when lambda_range_method='td_window'")
        lambda_start_idx, lambda_end_idx = estimate_lambda_range(
            z_chunk=z_chunk_t,
            z_pos_source=z_pos_filtered,
            N_lambda=total_projs,
            N_w=int(detector_rows),
            d_w=float(detector_psize_w),
            Nx=W,
            Ny=H,
            dx=float(dx),
            dy=float(dy),
            R0=float(sod),
            D=float(sdd),
            device=dev,
            dtype=dtype,
        )
        td_mask = td_mask.to(device=dev, dtype=dtype)
        index_theta = None
    else:
        raise ValueError(
            "lambda_range_method must be 'pi_line', 'approx_pi_line', or 'td_window'"
        )

    lam_start = max(0, int(lambda_start_idx))
    lam_end = int(lambda_end_idx)
    if lam_end <= lam_start:
        raise ValueError(f"Empty backprojection view range [{lam_start}, {lam_end})")

    if g_filtered_provider is not None:
        g_filtered_range = g_filtered_provider(lam_start, lam_end)
    else:
        if g_filtered is None:
            raise ValueError("g_filtered or g_filtered_provider is required")
        g_filtered_range = g_filtered[lam_start:lam_end]

    total_backproj = int(g_filtered_range.shape[0])
    f_chunk = torch.zeros((Bz, H, W), device=dev, dtype=dtype)
    step_chunk = max(1, int(backproject_lambda_chunk_size))

    for local_start in range(0, total_backproj, step_chunk):
        local_end = min(local_start + step_chunk, total_backproj)
        g6_subchunk = g_filtered_range[local_start:local_end].to(device=dev, dtype=dtype)
        if lambda_range_method == "td_window":
            g6_subchunk = g6_subchunk * td_mask.unsqueeze(0)
            index_theta_subchunk = torch.ones(
                (local_end - local_start, H, W, Bz), dtype=dtype, device=dev
            )
        else:
            index_theta_subchunk = index_theta[local_start:local_end]

        s_idx = lam_start + local_start
        e_idx = lam_start + local_end
        cos_phi = cos_all[s_idx:e_idx].view(-1, 1, 1, 1)
        sin_phi = sin_all[s_idx:e_idx].view(-1, 1, 1, 1)
        z_pos = z_pos_filtered[s_idx:e_idx].view(-1, 1, 1, 1)

        bp_kwargs = dict(
            g6_subchunk=g6_subchunk,
            delta_s=float(delta_s),
            index_theta_subchunk=index_theta_subchunk,
            x_vox=x_vox,
            y_vox=y_vox,
            z_chunk=z_chunk_t,
            cos_phi=cos_phi,
            sin_phi=sin_phi,
            z_pos=z_pos,
            detector_mode=detector_mode,
            detector_psize_u=float(detector_psize_u),
            detector_psize_w=float(detector_psize_w),
            detector_cols=int(detector_cols),
            detector_rows=int(detector_rows),
            sod=float(sod),
            sdd=float(sdd),
            col_coords=col_coords,
            row_coords=row_coords,
            device=dev,
            dtype=dtype,
        )
        if backproject_fn is backproject_chunk or interp_mode != "bilinear":
            bp_kwargs["interp_mode"] = interp_mode
        f_chunk = f_chunk + backproject_fn(**bp_kwargs)

    return f_chunk


__all__ = ["backproject_chunk", "katsevich_backproject"]
