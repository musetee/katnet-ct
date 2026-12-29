"""Helical weighted filtered backprojection (WFBP) after Stierstorfer et al. (2004).

Row-wise wedge rebinning to parallel geometry, cone-angle cosine weighting, a 1-D ramp filter
along the parallel detector coordinate, and a backprojection that averages every redundant
half-turn with the smooth trapezoid weight ``W_Q`` (``q_param`` = Q).

``reconstruct_stierstorfer_wfbp`` expects ascending source angles. ``run_wfbp`` feeds it scans
whose angles descend (clockwise rotation, e.g. Mayo GE and Siemens scans) by reversing the view
order: every view keeps its own angle and table position, so the reconstruction is unchanged.
The flying focal spot is not modelled (nominal helix), as in Helical FDK.

python -m KatNet.baseline.recon_wfbp --proj-folder <projections> --img-folder <vendor images> \\
    --output-dir outputs/wfbp --dicom-subfolder L014/fd --save-dicom
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from KatNet.io import (
    _save_dicom_volume,
    apply_reconstruction_hu_calibration,
    load_reconstruction_scan,
    save_tiff,
)
from KatNet.logging_utils import add_logging_arguments, configure_logging_from_args

logger = logging.getLogger(__spec__.name if __spec__ is not None else __name__)


def _ramp_filter_1d(
    n_t: int, dt_mm: float, window: str = "shepp-logan", device: torch.device = torch.device("cpu")
) -> tuple[torch.Tensor, int]:
    """Kak & Slaney (1988) discrete spatial Ram-Lak ramp filter FFT for zero-DC-bias FBP."""
    n_fft = 1 << math.ceil(math.log2(max(2 * n_t, 16)))
    n = np.arange(n_fft, dtype=np.float64)
    k = np.where(n <= n_fft // 2, n, n - n_fft)
    h = np.zeros(n_fft, dtype=np.float64)
    h[0] = 1.0 / (4.0 * float(dt_mm) ** 2)
    odd = (np.abs(k) % 2) == 1
    h[odd] = -1.0 / ((np.pi * k[odd] * float(dt_mm)) ** 2)
    h_freq = np.fft.rfft(h).real * float(dt_mm)

    freqs = np.fft.rfftfreq(n_fft, d=float(dt_mm))
    u = freqs / (0.5 / float(dt_mm))  # [0, 1]
    w_name = window.lower().replace("_", "-")
    if w_name in {"none", "ram-lak"}:
        apod = np.ones_like(u)
    elif w_name == "shepp-logan":
        apod = np.sinc(0.5 * u)
    elif w_name == "hann":
        apod = 0.5 * (1.0 + np.cos(np.pi * u))
    elif w_name == "cosine":
        apod = np.cos(0.5 * np.pi * u)
    else:
        raise ValueError(f"Unsupported ramp window: {window}")
    resp = torch.as_tensor((h_freq * apod).astype(np.float32), device=device)
    return resp, n_fft


def _wfbp_pruning_parameters(
    x_np: np.ndarray,
    y_np: np.ndarray,
    z_np: np.ndarray,
    phi_src: np.ndarray,
    *,
    sod: float,
    sdd: float,
    turn_z: float,
    z_intercept: float,
    half_det_w: float,
    w_min: float,
    w_max: float,
) -> tuple[float, float] | None:
    """Compute conservative cone-beam pruning parameters ``(alpha_max, z_cone_margin)``.

    Returns ``None`` when the geometry or voxel grid cannot be safely pruned
    (for example non-finite coordinates, degenerate distances, or voxels at or
    outside the source orbit radius), signalling an explicit fallback to
    evaluating every half-turn.
    """
    if x_np.size == 0 or y_np.size == 0 or z_np.size == 0 or phi_src.size == 0:
        return None
    scalars = (sod, sdd, turn_z, z_intercept, half_det_w, w_min, w_max)
    if not (all(math.isfinite(v) for v in scalars) and sod > 0.0 and sdd > 0.0):
        return None
    if not (
        np.isfinite(x_np).all()
        and np.isfinite(y_np).all()
        and np.isfinite(z_np).all()
        and np.isfinite(phi_src).all()
    ):
        return None
    x32 = np.abs(x_np.astype(np.float32)).astype(np.float64)
    y32 = np.abs(y_np.astype(np.float32)).astype(np.float64)
    r_max_f64 = math.sqrt(float(np.max(x_np * x_np) + np.max(y_np * y_np)))
    r_max_f32 = math.sqrt(float(np.max(x32 * x32) + np.max(y32 * y32)))
    r_max = max(r_max_f64, r_max_f32)
    if not math.isfinite(r_max) or r_max >= 0.9999 * sod:
        return None
    sod_pad = 2.0 * float(np.spacing(np.float32(max(sod, 1.0))))
    if sod <= sod_pad:
        return None
    t_bound = r_max + 8.0 * float(np.spacing(np.float32(max(r_max, 1.0))))
    sin_bound = min(t_bound / (sod - sod_pad), 0.9999)
    alpha_max = math.asin(sin_bound) + 4.0 * float(np.spacing(np.float32(math.pi / 2.0)))
    l_base = max(sod, 1.0) + t_bound
    l_par_max = l_base + 4.0 * float(np.spacing(np.float32(max(l_base, 1.0))))
    w_bound = max(half_det_w, 1e-6, abs(w_min), abs(w_max))
    z_cone_margin = w_bound * (l_par_max / sdd) * 1.05 + 1.0e-3
    if not (math.isfinite(alpha_max) and math.isfinite(z_cone_margin)):
        return None
    return alpha_max, z_cone_margin


def wfbp_active_half_turn_indices(
    *,
    z_sub_min: float,
    z_sub_max: float,
    theta_grid_np: np.ndarray,
    n_half: int,
    n_k_max: int,
    b0: int,
    b1: int,
    z_intercept: float,
    turn_z: float,
    alpha_max: float,
    z_cone_margin: float,
) -> list[int]:
    """Return half-turn indices ``k`` whose cone-beam axial envelope can intersect ``[z_sub_min, z_sub_max]``.

    Any omitted half-turn ``k`` is guaranteed to satisfy ``valid_k == False``
    identically for every voxel in the z-chunk across ``[b0, b1)``, preserving
    both numerator and Stierstorfer redundancy denominator ``den`` as well as
    ``missing_frac``.
    """
    n_theta = int(theta_grid_np.size)
    z_lo_req = float(z_sub_min) - float(z_cone_margin)
    z_hi_req = float(z_sub_max) + float(z_cone_margin)
    z_sub_mag = max(abs(float(z_sub_min)), abs(float(z_sub_max)))
    turn_z_f = float(turn_z)
    z_int_f = float(z_intercept)
    alpha_max_f = abs(float(alpha_max))
    active: list[int] = []
    for k in range(int(n_k_max)):
        s_idx = int(b0) + k * int(n_half)
        if s_idx >= n_theta:
            break
        e_idx = min(int(b1) + k * int(n_half), n_theta)
        th_slice = theta_grid_np[s_idx:e_idx]
        th_lo = float(np.min(th_slice))
        th_hi = float(np.max(th_slice))
        b_mag = max(abs(th_lo), abs(th_hi), 1.0) + alpha_max_f
        th_pad = 4.0 * float(np.spacing(np.float32(b_mag)))
        b_lo = th_lo - alpha_max_f - th_pad
        b_hi = th_hi + alpha_max_f + th_pad
        z_a = z_int_f + turn_z_f * b_lo
        z_b = z_int_f + turn_z_f * b_hi
        b_bound = max(abs(b_lo), abs(b_hi), 1.0)
        prod_mag = abs(turn_z_f) * b_bound
        z_term_mag = max(abs(z_int_f), prod_mag, z_sub_mag, 1.0)
        zs_f32_pad = (
            4.0 * float(np.spacing(np.float32(z_term_mag)))
            + 2.0 * abs(turn_z_f) * float(np.spacing(np.float32(b_bound)))
            + 2.0 * b_bound * float(np.spacing(np.float32(max(abs(turn_z_f), 1.0))))
        )
        if not (math.isfinite(z_a) and math.isfinite(z_b) and math.isfinite(zs_f32_pad)):
            active.append(k)
            continue
        zs_lo = min(z_a, z_b) - zs_f32_pad
        zs_hi = max(z_a, z_b) + zs_f32_pad
        if zs_hi < z_lo_req or zs_lo > z_hi_req:
            continue
        active.append(k)
    return active


def reconstruct_stierstorfer_wfbp(
    sinogram: np.ndarray | torch.Tensor,
    geometry: SimpleNamespace,
    *,
    device: torch.device | str = "cpu",
    q_param: float = 0.6,
    window: str = "shepp-logan",
    z_chunk_size: int = 16,
    theta_chunk_size: int = 64,
    fov_check_radius_mm: float = 90.0,
    fov_check_z_half_mm: float = 24.0,
    accelerated: bool = False,
) -> tuple[np.ndarray, float]:
    """Full-redundancy Stierstorfer (2004) WFBP with wedge parallel rebinning and fixed Q.

    Returns ``(volume_mu, missing_frac)`` where ``volume_mu`` has shape ``(D, H, W)``
    in linear attenuation units ``mm^-1`` and ``missing_frac`` is the fraction of
    ``(voxel, base_azimuth)`` pairs inside ``r <= fov_check_radius_mm, |z| <= fov_check_z_half_mm``
    that had zero valid detector-row hits across all redundant half-turns.

    When ``accelerated=True``, skips half-turns whose conservative cone-beam
    axial envelope lies strictly outside the current z-chunk while preserving
    the exact ramp filter, weighting, redundancy denominator, and missing-data
    accounting. Unsafe configurations fall back explicitly to all half-turns.
    """
    if not isinstance(accelerated, bool):
        raise TypeError("accelerated must be true or false")
    dev = torch.device(device)
    sino = torch.as_tensor(sinogram, device=dev, dtype=torch.float32)  # (N_views, V, U)
    n_views, n_rows, n_cols = sino.shape
    n_per_turn = int(geometry.projections_per_2pi)
    if n_per_turn % 2 != 0:
        raise ValueError(f"WFBP requires even views_per_turn, got {n_per_turn}")
    n_half = n_per_turn // 2

    sod = float(geometry.sod)
    sdd = float(geometry.sdd)
    pitch_mm = float(geometry.pitch_per_turn_orig)
    turn_z = pitch_mm / (2.0 * math.pi)
    delta_s = float(geometry.delta_s)
    lam0 = float(geometry.lambda_0)
    z_beg = float(geometry.gantry_begin_z)

    phi_src = np.asarray(geometry.source_pos, dtype=np.float64) + lam0
    zs_src = np.asarray(geometry.gantry_movements, dtype=np.float64) + z_beg
    col_rad = np.asarray(geometry.col_coords, dtype=np.float64)
    row_mm = np.asarray(geometry.row_coords, dtype=np.float64)
    du_rad = float(geometry.detector_psize_u)
    dw_mm = float(geometry.detector_psize_w)

    # Step A: Row-wise parallel wedge rebinning (theta = phi - alpha, t = SOD * sin(alpha))
    t_max = sod * math.sin(float(np.max(np.abs(col_rad))))
    n_t = n_cols
    dt_mm = float(2.0 * t_max / max(n_t - 1, 1))
    t_grid = torch.linspace(-t_max, t_max, n_t, device=dev, dtype=torch.float64)  # (N_t,)
    alpha_t = torch.asin(torch.clamp(t_grid / sod, -0.999999, 0.999999))  # (N_t,)

    # Choose uniform theta grid with exact step dtheta = |delta_s| so theta_0 + k*pi hits exact indices!
    dtheta = abs(delta_s)
    phi_min, phi_max = float(phi_src[0]), float(phi_src[-1])
    if phi_max < phi_min:
        raise ValueError("WFBP expects ascending source_pos angles")
    # Use full theta range aligned to phi_src grid: theta_j = phi_src[0] + j * dtheta
    n_theta = n_views
    theta_grid = torch.as_tensor(phi_src, device=dev, dtype=torch.float64)  # (N_theta,)

    # For each (theta, t), required gantry angle phi = theta + alpha(t)
    phi_req = theta_grid[:, None] + alpha_t[None, :]  # (N_theta, N_t)
    phi_idx = (phi_req - phi_min) / dtheta  # [0, n_views - 1]
    alpha_idx = (alpha_t - float(col_rad[0])) / du_rad  # [0, n_cols - 1]

    valid_rebin = (
        (phi_idx >= 0.0)
        & (phi_idx <= float(n_views - 1))
        & (alpha_idx[None, :] >= 0.0)
        & (alpha_idx[None, :] <= float(n_cols - 1))
    )
    phi_norm = (2.0 * phi_idx / max(n_views - 1, 1) - 1.0).to(torch.float32)
    alpha_norm = (2.0 * alpha_idx / max(n_cols - 1, 1) - 1.0).to(torch.float32)[None, :].expand(n_theta, n_t)
    # grid_sample on input (N_rows, 1, N_views, N_cols): x=col (alpha), y=view (phi)
    rebin_grid = torch.stack([alpha_norm, phi_norm], dim=-1)[None].expand(n_rows, -1, -1, -1)
    sino_v_view_u = sino.permute(1, 0, 2).unsqueeze(1).contiguous()  # (V, 1, N_views, U)
    g_par = F.grid_sample(
        sino_v_view_u, rebin_grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )[:, 0]  # (V, N_theta, N_t)
    g_par = g_par * valid_rebin[None].to(torch.float32)
    del sino, sino_v_view_u, rebin_grid, valid_rebin, phi_norm, alpha_norm, phi_req, phi_idx, alpha_idx

    # Step B: Cone-angle cosine weight cos(kappa) = SDD / sqrt(SDD^2 + w^2) + 1D ramp filter along t
    row_t = torch.as_tensor(row_mm, device=dev, dtype=torch.float32)
    cos_kappa = sdd / torch.sqrt(sdd * sdd + row_t * row_t)  # (V,)
    g_par = g_par * cos_kappa[:, None, None]

    ramp_resp, n_fft = _ramp_filter_1d(n_t, dt_mm, window=window, device=dev)
    # Filter in view chunks to keep peak VRAM small
    g_filt = torch.empty((n_theta, n_rows, n_t), device=dev, dtype=torch.float32)
    g_par_tv = g_par.permute(1, 0, 2).contiguous()  # (N_theta, V, N_t)
    del g_par
    for t0 in range(0, n_theta, 256):
        t1 = min(t0 + 256, n_theta)
        spec = torch.fft.rfft(g_par_tv[t0:t1], n=n_fft, dim=-1)
        filt = torch.fft.irfft(spec * ramp_resp[None, None, :], n=n_fft, dim=-1)[..., :n_t]
        g_filt[t0:t1] = filt
    del g_par_tv

    # Step C: Phase-normalized redundant 3D backprojection across all half-turns k
    x_np = np.asarray(geometry.x_coord, dtype=np.float64)
    y_np = np.asarray(geometry.y_coord, dtype=np.float64)
    z_np = np.asarray(geometry.z_coord, dtype=np.float64)
    x_t = torch.as_tensor(x_np, device=dev, dtype=torch.float32)
    y_t = torch.as_tensor(y_np, device=dev, dtype=torch.float32)
    z_t = torch.as_tensor(z_np, device=dev, dtype=torch.float32)
    D, H, W = int(z_t.numel()), int(y_t.numel()), int(x_t.numel())
    yy, xx = torch.meshgrid(y_t, x_t, indexing="ij")  # (H, W)
    fov_xy = (xx * xx + yy * yy) <= (fov_check_radius_mm ** 2)

    half_det_w = 0.5 * (n_rows - 1) * dw_mm
    w_min = float(row_mm[0])
    w_max = float(row_mm[-1])
    # Linear fit z_s(phi) = z_intercept + turn_z * phi (exact on our uniform helix)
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
    out_vol = torch.zeros((D, H, W), device=dev, dtype=torch.float32)
    missing_count = 0
    total_fov_checks = 0

    for z0 in range(0, D, z_chunk_size):
        z1 = min(z0 + z_chunk_size, D)
        z_sub = z_t[z0:z1]  # (Bz,)
        Bz = z1 - z0
        z_sub_min = float(np.min(z_np[z0:z1]))
        z_sub_max = float(np.max(z_np[z0:z1]))
        fov_z = z_sub.abs() <= fov_check_z_half_mm
        fov_mask = fov_z[:, None, None] & fov_xy[None, :, :]  # (Bz, H, W)
        fov_voxels = int(fov_mask.sum().item())

        acc = torch.zeros((Bz, H, W), device=dev, dtype=torch.float32)

        for b0 in range(0, n_half, theta_chunk_size):
            b1 = min(b0 + theta_chunk_size, n_half)
            B_th = b1 - b0
            base_idx = torch.arange(b0, b1, device=dev, dtype=torch.long)  # (B_th,)

            # Accumulate weighted sum and weight denominator across all half-turns k for this theta_0 chunk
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
                th_idx = base_idx + k * n_half  # (B_th,)
                in_range = th_idx < n_theta
                if not bool(in_range.any()):
                    continue
                valid_b = torch.nonzero(in_range, as_tuple=False).squeeze(-1)
                idx_k = th_idx[valid_b]  # (Bv,)
                Bv = int(idx_k.numel())
                th_k = theta_grid[idx_k].to(torch.float32)  # (Bv,)
                ct = torch.cos(th_k)[:, None, None]  # (Bv, 1, 1)
                st = torch.sin(th_k)[:, None, None]

                t_vox = -xx[None] * st + yy[None] * ct  # (Bv, H, W)
                s_vox = xx[None] * ct + yy[None] * st  # (Bv, H, W)
                # Wedge ray source angle beta_k = theta_k + asin(t_vox / SOD)
                sin_a = torch.clamp(t_vox / sod, -0.9999, 0.9999)
                alpha_k = torch.asin(sin_a)
                beta_k = th_k[:, None, None] + alpha_k
                zs_k = z_intercept + turn_z * beta_k  # (Bv, H, W)
                l_par = torch.sqrt(torch.clamp(sod * sod - t_vox * t_vox, min=1.0)) - s_vox  # (Bv, H, W)

                # Project onto detector row w_k: (Bv, Bz, H, W)
                w_k = (z_sub[None, :, None, None] - zs_k[:, None, :, :]) * (sdd / l_par[:, None, :, :])
                q_k = w_k.abs() / max(half_det_w, 1e-6)

                # Check both detector row bounds, t bounds, AND valid wedge-rebinning range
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

                # Stierstorfer smooth trapezoid weight W_Q(q)
                taper = torch.cos(0.5 * math.pi * torch.clamp((q_k - q_param) / max(1.0 - q_param, 1e-6), 0.0, 1.0))
                wq = torch.where(q_k <= q_param, torch.ones_like(q_k), taper * taper)
                wq = torch.where(valid_k, wq, torch.zeros_like(wq))

                t_norm = (2.0 * t_idx_f / max(n_t - 1, 1) - 1.0)[:, None].expand(Bv, Bz, H, W)
                w_norm = 2.0 * w_idx_f / max(n_rows - 1, 1) - 1.0
                grid = torch.stack([t_norm, w_norm], dim=-1).reshape(Bv, Bz * H, W, 2)
                det = g_filt[idx_k].unsqueeze(1)  # (Bv, 1, n_rows, n_t) — zero-copy across Bz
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

        out_vol[z0:z1] = acc

    missing_frac = float(missing_count / max(total_fov_checks, 1))
    return out_vol.detach().cpu().numpy().astype(np.float32), missing_frac


def wfbp_window_gain(window: str, u: np.ndarray) -> np.ndarray:
    """Apodization of the WFBP ramp filter at normalized frequency ``u`` (Nyquist = 1), as in
    ``_ramp_filter_1d``; used for the filter-window report."""
    u = np.asarray(u, dtype=np.float64)
    name = window.lower().replace("_", "-")
    if name in {"none", "ram-lak"}:
        return np.ones_like(u)
    if name == "shepp-logan":
        return np.sinc(0.5 * u)
    if name == "hann":
        return 0.5 * (1.0 + np.cos(np.pi * u))
    if name == "cosine":
        return np.cos(0.5 * np.pi * u)
    raise ValueError(f"Unsupported ramp window: {window}")


def ascending_view_order(sinogram: np.ndarray, geometry: SimpleNamespace) -> tuple[np.ndarray, SimpleNamespace]:
    """Return the scan with ascending source angles; reverse the views when they descend."""
    angles = np.asarray(geometry.source_pos, dtype=np.float64)
    if angles.size < 2 or angles[-1] >= angles[0]:
        return sinogram, geometry
    flipped = SimpleNamespace(**vars(geometry))
    flipped.source_pos = np.ascontiguousarray(angles[::-1])
    flipped.gantry_movements = np.ascontiguousarray(np.asarray(geometry.gantry_movements)[::-1])
    return np.ascontiguousarray(sinogram[::-1]), flipped


def run_wfbp(
        sinogram: np.ndarray,
        volume_shape: tuple[int, int, int],
        geometry: SimpleNamespace,
        args: argparse.Namespace) -> Path:
    """Reconstruct one scan with WFBP, convert to HU as selected by ``args`` and save it."""
    if not torch.cuda.is_available() and str(args.device).startswith("cuda"):
        raise RuntimeError("CUDA was requested but no CUDA device is available")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    window = str(getattr(args, "filter_name", "none") or "none")
    accelerated = bool(getattr(args, "accelerated", False))
    start = time.perf_counter()
    sino_ordered, geometry_ordered = ascending_view_order(np.asarray(sinogram), geometry)
    reconstruction, missing_frac = reconstruct_stierstorfer_wfbp(
        sino_ordered,
        geometry_ordered,
        device=args.device,
        q_param=float(getattr(args, "wfbp_q", 0.6)),
        window=window,
        z_chunk_size=int(getattr(args, "wfbp_z_chunk_size", 16)),
        theta_chunk_size=int(getattr(args, "wfbp_theta_chunk_size", 64)),
        accelerated=accelerated,
    )
    seconds = time.perf_counter() - start
    if tuple(reconstruction.shape) != tuple(volume_shape):
        logger.warning("WFBP output shape %s differs from requested shape %s", reconstruction.shape, volume_shape)
    if getattr(geometry, "flip_x_direction", False):
        reconstruction = np.flip(reconstruction, axis=2).copy()

    raw_min, raw_max = float(np.nanmin(reconstruction)), float(np.nanmax(reconstruction))
    reconstruction, calibration_info = apply_reconstruction_hu_calibration(reconstruction, geometry, args)
    logger.info("Calibration info: %s", calibration_info)

    explicit_dir = getattr(args, "reconstruction_output_dir", None)
    reconstruction_dir = Path(explicit_dir) if explicit_dir is not None else output_dir / args.dicom_subfolder
    if args.save_dicom:
        _save_dicom_volume(reconstruction.astype(np.float32, copy=False), reconstruction_dir, prefix="wfbp")
        reconstruction_path = reconstruction_dir
    else:
        reconstruction_dir.mkdir(parents=True, exist_ok=True)
        reconstruction_path = reconstruction_dir / "reconstruction.tiff"
        save_tiff(reconstruction_path, reconstruction)

    summary = {
        "algorithm": "helical WFBP (Stierstorfer 2004), wedge parallel rebinning, full redundancy",
        "q_param": float(getattr(args, "wfbp_q", 0.6)),
        "window": window,
        "accelerated": accelerated,
        "views_reversed": geometry_ordered is not geometry,
        "projection_folder": str(getattr(args, "proj_folder", "")),
        "reconstruction_shape_zyx": list(reconstruction.shape),
        "raw_reconstruction_min": raw_min,
        "raw_reconstruction_max": raw_max,
        "missing_fraction_central_fov": missing_frac,
        "reconstruction_output": str(reconstruction_path),
        "total_seconds": seconds,
        "calibration_info": calibration_info,
    }
    with (output_dir / "wfbp_summary.json").open("a", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    logger.info("WFBP completed in %.1f s (views reversed: %s)", seconds, summary["views_reversed"])
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Helical WFBP (Stierstorfer 2004) on the KatNet geometry.")
    parser.add_argument("--proj-folder", required=True)
    parser.add_argument("--img-folder", default=None)
    parser.add_argument("--projection-downsample-factor", type=int, default=1)
    parser.add_argument("--output-dir", default="outputs/wfbp")
    parser.add_argument("--dicom-subfolder", default="dicom")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--filter-name", choices=("none", "ram-lak", "shepp-logan", "cosine", "hann"),
                        default="shepp-logan", help="Apodization of the ramp filter (none = Ram-Lak)")
    parser.add_argument("--wfbp-q", type=float, default=0.6, help="Stierstorfer Q of the trapezoid weight")
    parser.add_argument("--wfbp-z-chunk-size", type=int, default=16)
    parser.add_argument("--wfbp-theta-chunk-size", type=int, default=64)
    parser.add_argument(
        "--accelerated",
        action="store_true",
        help="Enable opt-in exact pruning of inactive WFBP half-turns",
    )
    parser.add_argument("--no-hu-calibration", action="store_true")
    parser.add_argument("--manual-calibration", action="store_true")
    parser.add_argument("--a", type=float, default=None, help="Manual HU slope")
    parser.add_argument("--b", type=float, default=None, help="Manual HU intercept")
    parser.add_argument("--hu-factor", type=float, default=None)
    parser.add_argument("--save-dicom", action="store_true")
    parser.add_argument("--if-reverse-projection-order", action="store_true")
    add_logging_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging_from_args(args, default_log_file=Path(args.output_dir) / "katnet.log")
    loaded = load_reconstruction_scan(
        args.proj_folder,
        img_folder=args.img_folder,
        reverse_projection_order=args.if_reverse_projection_order,
        projection_downsample_factor=args.projection_downsample_factor,
    )
    run_wfbp(sinogram=loaded.sinogram, volume_shape=loaded.volume_shape, geometry=loaded.geometry, args=args)


if __name__ == "__main__":
    main()
