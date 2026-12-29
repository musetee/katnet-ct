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
import math
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .pi_line import (
    PiLineIndexTheta,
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


def active_z_slice_indices_for_piline(
    *,
    s_b_min_per_z: np.ndarray,
    s_t_max_per_z: np.ndarray,
    th_lo: float,
    th_hi: float,
    half_step: float,
    v_lo: float | None = None,
    v_hi: float | None = None,
) -> list[int]:
    """Return slice indices whose PI-line envelope overlaps the view subchunk.

    Slice ``j`` can receive a nonzero Voronoi overlap weight in the subchunk
    only if ``[s_b_min[j], s_t_max[j]]`` intersects
    ``[th_lo - half_step, th_hi + half_step]``. Optional tensor-dtype bounds
    ``v_lo``/``v_hi`` widen the interval conservatively so float32 rounding at
    large cumulative angles can never drop a boundary slice.
    """
    lo_bound = float(th_lo) - float(half_step)
    hi_bound = float(th_hi) + float(half_step)
    if v_lo is not None:
        lo_bound = min(lo_bound, float(v_lo))
    if v_hi is not None:
        hi_bound = max(hi_bound, float(v_hi))
    return [
        int(j)
        for j in range(int(s_b_min_per_z.size))
        if float(s_t_max_per_z[j]) >= lo_bound and float(s_b_min_per_z[j]) <= hi_bound
    ]


def backproject_chunk_accelerated(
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
    """Support-preserving Katsevich backprojection with z-invariant hoisting.

    Hoists z-independent transverse quantities to ``(B_lambda, 1, H, W)`` and
    samples ``g6_subchunk.unsqueeze(1)`` without replicating detector planes
    across ``Bz``, while preserving exact division order and autograd.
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

    v_star_2d = R0 - x_vox * cos_phi - y_vox * sin_phi
    trans_2d = -x_vox * sin_phi + y_vox * cos_phi
    if detector_mode == "flat":
        d_over_v_2d = D / v_star_2d
        alpha_star_2d = d_over_v_2d * trans_2d
        w_scale_2d = d_over_v_2d
    elif detector_mode == "curve":
        alpha_star_2d = torch.atan(trans_2d / v_star_2d)
        w_scale_2d = (D / v_star_2d) * torch.cos(alpha_star_2d)
    else:
        raise ValueError(f"Unsupported detector_mode: {detector_mode}")

    w_star = w_scale_2d * (z_vox - z_pos)

    col_t = as_1d_tensor(col_coords, device=device, dtype=dtype)
    row_t = as_1d_tensor(row_coords, device=device, dtype=dtype)

    alpha_idx_2d = (alpha_star_2d - col_t[0]) / float(detector_psize_u)
    w_idx = (w_star - row_t[0]) / float(detector_psize_w)

    valid_2d = (
        (v_star_2d > 0.0)
        & (alpha_idx_2d >= 0.0)
        & (alpha_idx_2d <= float(detector_cols - 1))
    )
    valid = valid_2d & (w_idx >= 0.0) & (w_idx <= float(detector_rows - 1))

    alpha_norm = (2.0 * alpha_idx_2d / max(detector_cols - 1, 1) - 1.0).expand(
        B_lambda, Bz, H, W
    )
    w_norm = 2.0 * w_idx / max(detector_rows - 1, 1) - 1.0
    grid = torch.stack((alpha_norm, w_norm), dim=-1).reshape(B_lambda, Bz * H, W, 2)

    det = g6_subchunk.unsqueeze(1)
    sampled = F.grid_sample(
        det, grid, mode=interp_mode, padding_mode="zeros", align_corners=True
    ).reshape(B_lambda, Bz, H, W)

    sampled = torch.where(valid, sampled / v_star_2d, torch.zeros_like(sampled))
    weighted = sampled * (index_theta_local * (abs(float(delta_s)) / (2.0 * torch.pi)))
    return weighted.sum(dim=0)


def _katsevich_backproject_pi_line_accelerated(
    *,
    g_filtered_range: torch.Tensor,
    index_theta: PiLineIndexTheta,
    lam_start: int,
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    z_pos_filtered: torch.Tensor,
    z_chunk_t: torch.Tensor,
    x_vox: torch.Tensor,
    y_vox: torch.Tensor,
    delta_s: float,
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
    step_chunk: int,
    interp_mode: str,
) -> torch.Tensor:
    """Accelerated PI-line backprojection loop with active-slice skipping."""
    total_backproj = int(g_filtered_range.shape[0])
    Bz = int(z_chunk_t.numel())
    H = int(x_vox.shape[2])
    W = int(x_vox.shape[3])

    s_b_min_t = index_theta.s_b_p.amin(dim=(0, 1))
    s_t_max_t = index_theta.s_t_p.amax(dim=(0, 1))
    s_b_min_z = s_b_min_t.detach().cpu().numpy()
    s_t_max_z = s_t_max_t.detach().cpu().numpy()
    theta_t_cpu = index_theta.theta_t.detach().cpu().numpy()
    half_t = 0.5 * index_theta.step
    half_step = float(half_t.item())

    use_autograd_acc = bool(
        torch.is_grad_enabled()
        and (
            g_filtered_range.requires_grad
            or z_chunk_t.requires_grad
            or x_vox.requires_grad
            or y_vox.requires_grad
            or cos_all.requires_grad
            or sin_all.requires_grad
            or z_pos_filtered.requires_grad
            or index_theta.theta_t.requires_grad
            or index_theta.s_b_p.requires_grad
            or index_theta.s_t_p.requires_grad
        )
    )
    slice_acc: list[torch.Tensor | None] | None = [None] * Bz if use_autograd_acc else None
    f_chunk = None if use_autograd_acc else torch.zeros((Bz, H, W), device=device, dtype=dtype)

    for local_start in range(0, total_backproj, step_chunk):
        local_end = min(local_start + step_chunk, total_backproj)
        theta_sub = index_theta.theta_t[local_start:local_end]
        th_slice = theta_t_cpu[local_start:local_end]
        th_lo = float(np.min(th_slice))
        th_hi = float(np.max(th_slice))
        v_lo = float((theta_sub - half_t).min().item())
        v_hi = float((theta_sub + half_t).max().item())
        active_js = active_z_slice_indices_for_piline(
            s_b_min_per_z=s_b_min_z,
            s_t_max_per_z=s_t_max_z,
            th_lo=th_lo,
            th_hi=th_hi,
            half_step=half_step,
            v_lo=v_lo,
            v_hi=v_hi,
        )
        if not active_js:
            continue

        is_contig = active_js == list(range(active_js[0], active_js[-1] + 1))
        if is_contig:
            j0, j1 = active_js[0], active_js[-1] + 1
            z_sub = z_chunk_t[j0:j1]
            s_b_sub = index_theta.s_b_p[:, :, j0:j1]
            s_t_sub = index_theta.s_t_p[:, :, j0:j1]
        else:
            idx_t = torch.tensor(active_js, device=device, dtype=torch.long)
            z_sub = z_chunk_t.index_select(0, idx_t)
            s_b_sub = index_theta.s_b_p.index_select(2, idx_t)
            s_t_sub = index_theta.s_t_p.index_select(2, idx_t)

        theta_v = theta_sub.view(-1, 1, 1, 1)
        lo = torch.maximum(theta_v - half_t, s_b_sub.unsqueeze(0))
        hi = torch.minimum(theta_v + half_t, s_t_sub.unsqueeze(0))
        index_theta_subchunk = torch.clamp(
            (hi - lo) / index_theta.step, min=0.0, max=1.0
        ).to(dtype=index_theta.dtype)

        g6_subchunk = g_filtered_range[local_start:local_end].to(device=device, dtype=dtype)
        s_idx = lam_start + local_start
        e_idx = lam_start + local_end
        cos_phi = cos_all[s_idx:e_idx].view(-1, 1, 1, 1)
        sin_phi = sin_all[s_idx:e_idx].view(-1, 1, 1, 1)
        z_pos = z_pos_filtered[s_idx:e_idx].view(-1, 1, 1, 1)

        contrib = backproject_chunk_accelerated(
            g6_subchunk=g6_subchunk,
            delta_s=float(delta_s),
            index_theta_subchunk=index_theta_subchunk,
            x_vox=x_vox,
            y_vox=y_vox,
            z_chunk=z_sub,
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
            device=device,
            dtype=dtype,
            interp_mode=interp_mode,
        )
        if use_autograd_acc:
            assert slice_acc is not None
            for local_j, slice_j in enumerate(active_js):
                c_j = contrib[local_j]
                prev = slice_acc[slice_j]
                slice_acc[slice_j] = c_j if prev is None else prev + c_j
        else:
            assert f_chunk is not None
            if is_contig:
                f_chunk[j0:j1] += contrib
            else:
                f_chunk.index_add_(0, idx_t, contrib)

    if use_autograd_acc:
        assert slice_acc is not None
        zero_slice: torch.Tensor | None = None
        out_slices: list[torch.Tensor] = []
        for acc_j in slice_acc:
            if acc_j is None:
                if zero_slice is None:
                    zero_slice = torch.zeros((H, W), device=device, dtype=dtype)
                out_slices.append(zero_slice)
            else:
                out_slices.append(acc_j)
        f_chunk = torch.stack(out_slices, dim=0)
        if not f_chunk.requires_grad:
            zero_link: torch.Tensor | None = None
            for tensor in (
                g_filtered_range,
                z_chunk_t,
                x_vox,
                y_vox,
                cos_all,
                sin_all,
                z_pos_filtered,
                index_theta.theta_t,
                index_theta.s_b_p,
                index_theta.s_t_p,
            ):
                if tensor.requires_grad:
                    term = tensor.sum().to(device=device, dtype=dtype) * 0.0
                    zero_link = term if zero_link is None else zero_link + term
            if zero_link is not None:
                f_chunk = f_chunk + zero_link
    assert f_chunk is not None
    return f_chunk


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
    accelerated: bool = False,
    exact_pi_step: bool | None = None,
) -> torch.Tensor:
    """Backproject one ``z`` chunk; returns ``(Bz, H, W)``.

    Filtered view ``k`` is placed at the CF1 half-step midpoint: transverse
    angle ``view_angles[k] + 0.5 * delta_s`` and source height
    ``source_z[k] + (pitch_per_turn_orig / (2*pi)) * (0.5 * delta_s)``.

    When ``accelerated=True`` with ``lambda_range_method='pi_line'`` and the
    default ``backproject_fn``, backprojection uses exact active-slice skipping,
    z-invariant transverse hoisting, zero-copy detector sampling, and the
    high-precision ``abs(float(delta_s))`` PI-line angular step. Unsupported
    configurations fall back explicitly to the standard path.
    """
    if interp_mode not in {"bilinear", "bicubic"}:
        raise ValueError(f"interp_mode must be 'bilinear' or 'bicubic', got {interp_mode!r}")
    if not isinstance(accelerated, bool):
        raise TypeError("accelerated must be true or false")
    if exact_pi_step is not None and not isinstance(exact_pi_step, bool):
        raise TypeError("exact_pi_step must be true, false, or None")

    use_accelerated = False
    if accelerated:
        if lambda_range_method != "pi_line":
            logger.info(
                "Opt-in Katsevich acceleration requires lambda_range_method='pi_line' "
                "(got %r); falling back to the standard backprojection path",
                lambda_range_method,
            )
        elif backproject_fn is not backproject_chunk:
            logger.info(
                "Opt-in Katsevich acceleration cannot wrap a custom backproject_fn; "
                "falling back to the standard backprojection path"
            )
        else:
            use_accelerated = True

    use_exact_pi_step = use_accelerated if exact_pi_step is None else exact_pi_step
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

    if use_accelerated:
        col_check = as_1d_tensor(col_coords, device=dev, dtype=dtype)
        row_check = as_1d_tensor(row_coords, device=dev, dtype=dtype)
        x_check = as_1d_tensor(x, device=dev, dtype=dtype)
        y_check = as_1d_tensor(y, device=dev, dtype=dtype)
        finite_inputs = (
            bool(torch.isfinite(z_pos_filtered).all())
            and bool(torch.isfinite(phi_all).all())
            and bool(torch.isfinite(z_chunk_t).all())
            and bool(torch.isfinite(x_check).all())
            and bool(torch.isfinite(y_check).all())
            and bool(torch.isfinite(x_vox).all())
            and bool(torch.isfinite(y_vox).all())
            and bool(torch.isfinite(col_check).all())
            and bool(torch.isfinite(row_check).all())
            and math.isfinite(float(sod))
            and float(sod) > 0.0
            and math.isfinite(float(sdd))
            and float(sdd) > 0.0
            and math.isfinite(float(detector_psize_u))
            and float(detector_psize_u) > 0.0
            and math.isfinite(float(detector_psize_w))
            and float(detector_psize_w) > 0.0
            and math.isfinite(float(delta_s))
            and float(delta_s) != 0.0
        )
        if not finite_inputs:
            logger.info(
                "Opt-in Katsevich acceleration requires finite geometry, source "
                "positions/angles, and voxel/detector coordinates; falling back "
                "to the standard backprojection path"
            )
            use_accelerated = False
            if exact_pi_step is None:
                use_exact_pi_step = False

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
            exact_step=use_exact_pi_step,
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
    step_chunk = max(1, int(backproject_lambda_chunk_size))

    if use_accelerated and isinstance(index_theta, PiLineIndexTheta):
        finite_piline = (
            bool(torch.isfinite(index_theta.s_b_p).all())
            and bool(torch.isfinite(index_theta.s_t_p).all())
            and bool(torch.isfinite(index_theta.theta_t).all())
            and bool(torch.isfinite(index_theta.step).all())
        )
        if finite_piline:
            return _katsevich_backproject_pi_line_accelerated(
                g_filtered_range=g_filtered_range,
                index_theta=index_theta,
                lam_start=lam_start,
                cos_all=cos_all,
                sin_all=sin_all,
                z_pos_filtered=z_pos_filtered,
                z_chunk_t=z_chunk_t,
                x_vox=x_vox,
                y_vox=y_vox,
                delta_s=float(delta_s),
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
                step_chunk=step_chunk,
                interp_mode=interp_mode,
            )
        logger.info(
            "Opt-in Katsevich acceleration encountered non-finite PI-line "
            "bounds; falling back to the standard backprojection path"
        )
        if exact_pi_step is None:
            index_theta = PiLineIndexTheta(
                theta_t=index_theta.theta_t,
                s_b_p=index_theta.s_b_p,
                s_t_p=index_theta.s_t_p,
            )

    f_chunk = torch.zeros((Bz, H, W), device=dev, dtype=dtype)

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
