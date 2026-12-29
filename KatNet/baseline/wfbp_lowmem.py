"""Chunked helical WFBP following Stierstorfer et al. (2004).

Pass a host sinogram of shape (views, rows, columns) and the same geometry
as in recon_wfbp. Use device="cuda" for GPU computation. The full rebinned
and filtered projections remain in host memory. The sampling grid spans
all angles and columns on the compute device.

To compare filters while sharing the rebinning step::

    scan = wedge_rebin_to_cpu(sinogram, geometry, device="cpu")
    for window in ("none", "hann"):
        volume, missing = ramp_and_backproject_wfbp(scan, window=window)
"""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from KatNet.baseline.recon_wfbp import (
    _ramp_filter_1d,
    _wfbp_pruning_parameters,
    ascending_view_order,
    wfbp_active_half_turn_indices,
)

logger = logging.getLogger(__name__)
RAMP_VIEW_CHUNK = 256


def _check_chunks(*sizes):
    if any(not isinstance(n, (int, np.integer)) or n <= 0 for n in sizes):
        raise ValueError("Chunk sizes must be positive integers")


def _empty_cache(dev):
    if dev.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def wedge_rebin_to_cpu(sinogram, geometry, device="cpu", *, row_chunk_size=16,
                       theta_chunk_size=4096):
    """Step A + cos(kappa). Returns a namespace with ``g_par`` (CPU float32,
    ``(n_theta, n_rows, n_t)``), the ascending-order geometry ``geom`` and the t grid."""
    _check_chunks(row_chunk_size, theta_chunk_size)
    dev = torch.device(device)
    sino_np = sinogram.detach().cpu().numpy() if torch.is_tensor(sinogram) else np.asarray(sinogram)
    n_views, n_rows, n_cols = sino_np.shape
    # orientation exactly as KatNet (geometry only; the views are reversed per row chunk)
    _, geom = ascending_view_order(sino_np[:0], geometry)
    reverse = geom is not geometry

    n_per_turn = int(geom.projections_per_2pi)
    if n_per_turn % 2 != 0:
        raise ValueError(f"WFBP requires even views_per_turn, got {n_per_turn}")
    sod = float(geom.sod)
    sdd = float(geom.sdd)
    delta_s = float(geom.delta_s)
    lam0 = float(geom.lambda_0)
    phi_src = np.asarray(geom.source_pos, dtype=np.float64) + lam0
    col_rad = np.asarray(geom.col_coords, dtype=np.float64)
    row_mm = np.asarray(geom.row_coords, dtype=np.float64)
    du_rad = float(geom.detector_psize_u)

    t_max = sod * math.sin(float(np.max(np.abs(col_rad))))
    n_t = n_cols
    dt_mm = float(2.0 * t_max / max(n_t - 1, 1))
    t_grid = torch.linspace(-t_max, t_max, n_t, device=dev, dtype=torch.float64)
    alpha_t = torch.asin(torch.clamp(t_grid / sod, -0.999999, 0.999999))
    dtheta = abs(delta_s)
    phi_min, phi_max = float(phi_src[0]), float(phi_src[-1])
    if phi_max < phi_min:
        raise ValueError("WFBP expects ascending source_pos angles")
    n_theta = n_views
    theta_grid = torch.as_tensor(phi_src, device=dev, dtype=torch.float64)

    phi_req = theta_grid[:, None] + alpha_t[None, :]
    phi_idx = (phi_req - phi_min) / dtheta
    alpha_idx = (alpha_t - float(col_rad[0])) / du_rad
    valid_rebin = (
        (phi_idx >= 0.0)
        & (phi_idx <= float(n_views - 1))
        & (alpha_idx[None, :] >= 0.0)
        & (alpha_idx[None, :] <= float(n_cols - 1))
    ).to(torch.float32)                                       # (N_theta, N_t)
    phi_norm = (2.0 * phi_idx / max(n_views - 1, 1) - 1.0).to(torch.float32)
    alpha_norm = (2.0 * alpha_idx / max(n_cols - 1, 1) - 1.0).to(torch.float32)[None, :].expand(n_theta, n_t)
    grid = torch.stack([alpha_norm, phi_norm], dim=-1)[None]  # (1, N_theta, N_t, 2)
    del phi_req, phi_idx, alpha_idx, phi_norm, alpha_norm

    row_t = torch.as_tensor(row_mm, device=dev, dtype=torch.float32)
    cos_kappa = sdd / torch.sqrt(sdd * sdd + row_t * row_t)  # (V,)

    g_par = torch.empty((n_theta, n_rows, n_t), dtype=torch.float32)
    for v0 in range(0, n_rows, int(row_chunk_size)):
        v1 = min(v0 + int(row_chunk_size), n_rows)
        chunk = sino_np[::-1, v0:v1, :] if reverse else sino_np[:, v0:v1, :]
        inp = torch.as_tensor(np.ascontiguousarray(chunk, dtype=np.float32), device=dev)
        inp = inp.permute(1, 0, 2).unsqueeze(0).contiguous()  # (1, Bv, N_views, U)
        for th0 in range(0, n_theta, int(theta_chunk_size)):
            th1 = min(th0 + int(theta_chunk_size), n_theta)
            out = F.grid_sample(inp, grid[:, th0:th1], mode="bilinear", padding_mode="zeros",
                                align_corners=True)[0]      # (Bv, Tc, N_t)
            out = out * valid_rebin[th0:th1][None]
            out = out * cos_kappa[v0:v1, None, None]
            g_par[th0:th1, v0:v1, :] = out.permute(1, 0, 2).cpu()
            del out
        del inp
    del grid, valid_rebin, theta_grid, t_grid, alpha_t
    _empty_cache(dev)
    return SimpleNamespace(g_par=g_par, geom=geom, views_reversed=reverse, t_max=t_max,
                           n_t=n_t, dt_mm=dt_mm)


@torch.no_grad()
def ramp_filter_to_cpu(rebinned, *, window, device="cpu"):
    """Step B: 1-D ramp filter along t, 256 views at a time; returns CPU ``g_filt``."""
    dev = torch.device(device)
    g_par = rebinned.g_par
    n_theta = g_par.shape[0]
    ramp_resp, n_fft = _ramp_filter_1d(rebinned.n_t, rebinned.dt_mm, window=window, device=dev)
    g_filt = torch.empty_like(g_par)
    for t0 in range(0, n_theta, RAMP_VIEW_CHUNK):
        t1 = min(t0 + RAMP_VIEW_CHUNK, n_theta)
        spec = torch.fft.rfft(g_par[t0:t1].to(dev), n=n_fft, dim=-1)
        filt = torch.fft.irfft(spec * ramp_resp[None, None, :], n=n_fft, dim=-1)[..., :rebinned.n_t]
        g_filt[t0:t1] = filt.cpu()
        del spec, filt
    _empty_cache(dev)
    return g_filt


@torch.no_grad()
def backproject_wfbp(g_filt, rebinned, *, device="cpu", q_param=0.6, z_chunk_size=4,
                     theta_chunk_size=16, fov_check_radius_mm=90.0, fov_check_z_half_mm=24.0,
                     accelerated=False):
    """Step C of the reference with ``g_filt`` on the CPU. Returns ``(volume, missing_frac)``."""
    if not isinstance(accelerated, bool):
        raise TypeError("accelerated must be true or false")
    dev = torch.device(device)
    _check_chunks(z_chunk_size, theta_chunk_size)
    geom = rebinned.geom
    n_theta, n_rows, n_t = g_filt.shape
    n_half = int(geom.projections_per_2pi) // 2
    sod = float(geom.sod)
    sdd = float(geom.sdd)
    turn_z = float(geom.pitch_per_turn_orig) / (2.0 * math.pi)
    dtheta = abs(float(geom.delta_s))
    phi_src = np.asarray(geom.source_pos, dtype=np.float64) + float(geom.lambda_0)
    zs_src = np.asarray(geom.gantry_movements, dtype=np.float64) + float(geom.gantry_begin_z)
    row_mm = np.asarray(geom.row_coords, dtype=np.float64)
    dw_mm = float(geom.detector_psize_w)
    phi_min, phi_max = float(phi_src[0]), float(phi_src[-1])
    t_max, dt_mm = rebinned.t_max, rebinned.dt_mm
    theta_grid = torch.as_tensor(phi_src, device=dev, dtype=torch.float64)

    x_np = np.asarray(geom.x_coord, dtype=np.float64)
    y_np = np.asarray(geom.y_coord, dtype=np.float64)
    z_np = np.asarray(geom.z_coord, dtype=np.float64)
    x_t = torch.as_tensor(x_np, device=dev, dtype=torch.float32)
    y_t = torch.as_tensor(y_np, device=dev, dtype=torch.float32)
    z_t = torch.as_tensor(z_np, device=dev, dtype=torch.float32)
    D, H, W = int(z_t.numel()), int(y_t.numel()), int(x_t.numel())
    yy, xx = torch.meshgrid(y_t, x_t, indexing="ij")
    fov_xy = (xx * xx + yy * yy) <= (fov_check_radius_mm ** 2)

    half_det_w = 0.5 * (n_rows - 1) * dw_mm
    w_min = float(row_mm[0])
    w_max = float(row_mm[-1])
    z_intercept = float(zs_src[0] - turn_z * phi_src[0])

    pruning_params = None
    if accelerated:
        pruning_params = _wfbp_pruning_parameters(
            x_np,
            y_np,
            z_np,
            phi_src,
            sod=sod,
            sdd=sdd,
            turn_z=turn_z,
            z_intercept=z_intercept,
            half_det_w=half_det_w,
            w_min=w_min,
            w_max=w_max,
        )
        if pruning_params is None:
            logger.info(
                "Opt-in WFBP half-turn pruning is not safe for this geometry "
                "or voxel grid; falling back to evaluating all half-turns"
            )

    n_k_max = (n_theta + n_half - 1) // n_half
    out_vol = torch.zeros((D, H, W), dtype=torch.float32)     # CPU
    missing_count = 0
    total_fov_checks = 0

    for z0 in range(0, D, z_chunk_size):
        z1 = min(z0 + z_chunk_size, D)
        z_sub = z_t[z0:z1]
        Bz = z1 - z0
        z_sub_min = float(np.min(z_np[z0:z1]))
        z_sub_max = float(np.max(z_np[z0:z1]))
        fov_z = z_sub.abs() <= fov_check_z_half_mm
        fov_mask = fov_z[:, None, None] & fov_xy[None, :, :]
        fov_voxels = int(fov_mask.sum().item())
        acc = torch.zeros((Bz, H, W), device=dev, dtype=torch.float32)

        for b0 in range(0, n_half, theta_chunk_size):
            b1 = min(b0 + theta_chunk_size, n_half)
            B_th = b1 - b0
            base_idx = torch.arange(b0, b1, device=dev, dtype=torch.long)
            num = torch.zeros((B_th, Bz, H, W), device=dev, dtype=torch.float32)
            den = torch.zeros((B_th, Bz, H, W), device=dev, dtype=torch.float32)

            if pruning_params is not None:
                alpha_max, z_cone_margin = pruning_params
                k_indices = wfbp_active_half_turn_indices(
                    z_sub_min=z_sub_min,
                    z_sub_max=z_sub_max,
                    theta_grid_np=phi_src,
                    n_half=n_half,
                    n_k_max=n_k_max,
                    b0=b0,
                    b1=b1,
                    z_intercept=z_intercept,
                    turn_z=turn_z,
                    alpha_max=alpha_max,
                    z_cone_margin=z_cone_margin,
                )
            else:
                k_indices = range(n_k_max)

            for k in k_indices:
                th_idx = base_idx + k * n_half
                in_range = th_idx < n_theta
                if not bool(in_range.any()):
                    continue
                valid_b = torch.nonzero(in_range, as_tuple=False).squeeze(-1)
                idx_k = th_idx[valid_b]
                Bv = int(idx_k.numel())
                th_k = theta_grid[idx_k].to(torch.float32)
                ct = torch.cos(th_k)[:, None, None]
                st = torch.sin(th_k)[:, None, None]

                t_vox = -xx[None] * st + yy[None] * ct
                s_vox = xx[None] * ct + yy[None] * st
                sin_a = torch.clamp(t_vox / sod, -0.9999, 0.9999)
                alpha_k = torch.asin(sin_a)
                beta_k = th_k[:, None, None] + alpha_k
                zs_k = z_intercept + turn_z * beta_k
                l_par = torch.sqrt(torch.clamp(sod * sod - t_vox * t_vox, min=1.0)) - s_vox

                w_k = (z_sub[None, :, None, None] - zs_k[:, None, :, :]) * (sdd / l_par[:, None, :, :])
                q_k = w_k.abs() / max(half_det_w, 1e-6)

                t_idx_f = (t_vox + t_max) / dt_mm
                w_idx_f = (w_k - w_min) / dw_mm
                in_phi_rebin = (beta_k >= phi_min) & (beta_k <= phi_max)
                valid_k = (
                    (l_par[:, None] > 0.0)
                    & in_phi_rebin[:, None]
                    & (t_idx_f[:, None] >= 0.0)
                    & (t_idx_f[:, None] <= float(n_t - 1))
                    & (w_idx_f >= 0.0)
                    & (w_idx_f <= float(n_rows - 1))
                    & (q_k < 1.0)
                )
                if not bool(valid_k.any()):
                    continue

                taper = torch.cos(0.5 * math.pi * torch.clamp((q_k - q_param) / max(1.0 - q_param, 1e-6), 0.0, 1.0))
                wq = torch.where(q_k <= q_param, torch.ones_like(q_k), taper * taper)
                wq = torch.where(valid_k, wq, torch.zeros_like(wq))

                t_norm = (2.0 * t_idx_f / max(n_t - 1, 1) - 1.0)[:, None].expand(Bv, Bz, H, W)
                w_norm = 2.0 * w_idx_f / max(n_rows - 1, 1) - 1.0
                grid = torch.stack([t_norm, w_norm], dim=-1).reshape(Bv, Bz * H, W, 2)
                det = g_filt[idx_k.cpu()].to(dev).unsqueeze(1)    # only the Bv views needed
                sampled = F.grid_sample(
                    det, grid, mode="bilinear", padding_mode="zeros", align_corners=True
                ).reshape(Bv, Bz, H, W)

                num[valid_b] += wq * sampled
                den[valid_b] += wq

            if fov_voxels > 0:
                total_fov_checks += B_th * fov_voxels
                missing_count += int(((den <= 1e-12) & fov_mask[None]).sum().item())

            safe_den = torch.where(den > 1e-12, den, torch.ones_like(den))
            contrib = torch.where(den > 1e-12, num / safe_den, torch.zeros_like(num))
            acc += contrib.sum(dim=0) * dtheta
            del num, den, safe_den, contrib

        out_vol[z0:z1] = acc.cpu()
        del acc

    _empty_cache(dev)
    missing_frac = float(missing_count / max(total_fov_checks, 1))
    return out_vol.numpy().astype(np.float32, copy=False), missing_frac


def ramp_and_backproject_wfbp(rebinned, *, window, q_param=0.6, device="cpu", z_chunk_size=4,
                              theta_chunk_size=16, accelerated=False, **fov):
    """Steps B + C for one ramp window on an already rebinned scan."""
    g_filt = ramp_filter_to_cpu(rebinned, window=window, device=device)
    try:
        return backproject_wfbp(g_filt, rebinned, device=device, q_param=q_param,
                                z_chunk_size=z_chunk_size, theta_chunk_size=theta_chunk_size,
                                accelerated=accelerated, **fov)
    finally:
        del g_filt


def wfbp_reconstruct_lowmem(sinogram, geometry, *, device="cpu", q_param=0.6,
                            window="shepp-logan", row_chunk_size=16, z_chunk_size=4,
                            theta_chunk_size=16, accelerated=False, **fov):
    """Reconstruct ascending or descending scans, returning (volume_mu, missing_frac).

    The float32 output array has shape (z, y, x) in inverse mm. The second
    value is the fraction of voxel and base-angle pairs with no coverage
    in the check region defined by fov_check_radius_mm and fov_check_z_half_mm.
    Use window="none" for Ram-Lak or "hann" for Hann apodization. Pass
    ``accelerated=True`` to skip provably inactive half-turns.
    """
    rebinned = wedge_rebin_to_cpu(sinogram, geometry, device, row_chunk_size=row_chunk_size)
    return ramp_and_backproject_wfbp(rebinned, window=window, q_param=q_param, device=device,
                                     z_chunk_size=z_chunk_size,
                                     theta_chunk_size=theta_chunk_size,
                                     accelerated=accelerated, **fov)
