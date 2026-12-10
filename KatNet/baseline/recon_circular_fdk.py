"""Circular-orbit and short-scan FDK baselines on the curved detector.

* reconstruct_circular_fdk: full-scan (360 degree) circular cone-beam FDK
  (Feldkamp, Davis and Kress, J. Opt. Soc. Am. A 1(6), 1984) for simulated circular
  scans; the source stays at z = gantry_begin_z and every view weighs 1/2.
* reconstruct_parker_fdk: helical FDK that uses, for each slice, only the short scan
  of pi + 2 gamma_m around the source angle facing that slice, with Parker weights
  (Parker, Med. Phys. 9(2), 1982) on the redundant edges.

Both expect source_pos in ascending order (counter-clockwise); for a clockwise scan,
reorder the views first with KatNet.baseline.recon_wfbp.ascending_view_order. Both
return (attenuation volume (z, y, x) in 1/mm, missing-ray fraction); the
missing-ray fraction is counted inside a fixed check region (fov_check_radius_mm
/ fov_check_z_half_mm for circular FDK; 90 mm radius and |z| <= 24 mm for Parker).
Flying focal spot is not modelled.

Parker's ``gamma_m_deg`` must be at least the detector fan half-angle. Its default (12.5
degrees) comes from the simulated head scanner it was written for; for clinical scanners
pass ``gamma_m_deg=fan_half_angle_deg(geometry)`` (about 25 degrees for the Mayo scans).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


def fan_half_angle_deg(geometry: SimpleNamespace) -> float:
    """Largest detector column angle from the central ray, plus half a column, in degrees."""
    columns = np.abs(np.asarray(geometry.col_coords, dtype=np.float64))
    return math.degrees(float(columns.max()) + 0.5 * float(geometry.detector_psize_u))


def _curved_equiangular_ramp_kernel(
    n_cols: int,
    du_rad: float,
    *,
    window: str = "shepp-logan",
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, int]:
    """Kak & Slaney (1988) discrete equiangular curved-detector ramp filter (zero DC bias)."""
    n_fft = 1 << math.ceil(math.log2(max(2 * n_cols, 16)))
    n = np.arange(n_fft, dtype=np.float64)
    k = np.where(n <= n_fft // 2, n, n - n_fft)
    h = np.zeros(n_fft, dtype=np.float64)
    h[0] = 1.0 / (4.0 * float(du_rad) ** 2)
    odd = (np.abs(k) % 2) == 1
    h[odd] = -1.0 / ((np.pi * np.sin(k[odd] * float(du_rad))) ** 2)
    h_freq = np.fft.rfft(h).real * float(du_rad)

    freqs = np.fft.rfftfreq(n_fft, d=float(du_rad))
    u = freqs / (0.5 / float(du_rad))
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
    return torch.as_tensor((h_freq * apod).astype(np.float32), device=device), n_fft


def reconstruct_circular_fdk(
    sinogram: np.ndarray | torch.Tensor,
    geometry: SimpleNamespace,
    *,
    device: torch.device | str = "cpu",
    window: str = "shepp-logan",
    z_chunk_size: int = 16,
    view_chunk_size: int = 64,
    fov_check_radius_mm: float = 90.0,
    fov_check_z_half_mm: float = 58.0,
) -> tuple[np.ndarray, float]:
    """Exact 360-deg curved-detector Circular Cone-Beam FDK (returns ``(vol_mu, missing_frac)``).

    Follows the exact projection convention of ``head_cone_beam.project_analytic_sinograms``:
      - ``p_src(phi) = (R cos phi, R sin phi, z_s)``, ``z_s == 0``
      - ``v* = R - x cos phi - y sin phi``, ``u* = -x sin phi + y cos phi``
      - ``alpha* = atan2(u*, v*)``, ``w* = SDD * (z - z_s) / sqrt(v*^2 + u*^2)``
      - Cosine pre-weight ``SOD * cos(alpha) * SDD / sqrt(SDD^2 + w^2)``
      - Equiangular Ram-Lak + Shepp-Logan ramp filter along ``u``
      - Full-scan redundancy weight ``0.5 * delta_s / (v*^2 + u*^2)``
    """
    dev = torch.device(device)
    sino = torch.as_tensor(sinogram, device=dev, dtype=torch.float32)  # (N_views, V, U)
    n_views, n_rows, n_cols = sino.shape
    sod = float(geometry.sod)
    sdd = float(geometry.sdd)
    delta_s = abs(float(geometry.delta_s))
    col_rad = np.asarray(geometry.col_coords, dtype=np.float64)
    row_mm = np.asarray(geometry.row_coords, dtype=np.float64)
    du_rad = float(geometry.detector_psize_u)
    dw_mm = float(geometry.detector_psize_w)

    phi_all = torch.as_tensor(
        np.asarray(geometry.source_pos, dtype=np.float64) + float(geometry.lambda_0),
        device=dev,
        dtype=torch.float32,
    )
    zs_all = torch.as_tensor(
        np.asarray(geometry.gantry_movements, dtype=np.float64) + float(geometry.gantry_begin_z),
        device=dev,
        dtype=torch.float32,
    )
    alpha_t = torch.as_tensor(col_rad, device=dev, dtype=torch.float32)
    w_t = torch.as_tensor(row_mm, device=dev, dtype=torch.float32)

    # Step 1: Cosine pre-weighting & 1D equiangular curved-detector ramp filtering (chunked along views)
    pre_w = sod * torch.cos(alpha_t[None, :]) * (sdd / torch.sqrt(sdd * sdd + w_t[:, None] ** 2))
    ramp_resp, n_fft = _curved_equiangular_ramp_kernel(n_cols, du_rad, window=window, device=dev)

    g_filt = torch.empty((n_views, n_rows, n_cols), device=dev, dtype=torch.float32)
    with torch.inference_mode():
        for v0 in range(0, n_views, 256):
            v1 = min(v0 + 256, n_views)
            blk = sino[v0:v1] * pre_w[None, :, :]
            spec = torch.fft.rfft(blk, n=n_fft, dim=-1)
            g_filt[v0:v1] = torch.fft.irfft(spec * ramp_resp[None, None, :], n=n_fft, dim=-1)[..., :n_cols]
    del sino

    # Step 2: 3D voxel-driven cone-beam backprojection in (z_chunk, view_chunk) tiles
    x_t = torch.as_tensor(np.asarray(geometry.x_coord, dtype=np.float64), device=dev, dtype=torch.float32)
    y_t = torch.as_tensor(np.asarray(geometry.y_coord, dtype=np.float64), device=dev, dtype=torch.float32)
    z_t = torch.as_tensor(np.asarray(geometry.z_coord, dtype=np.float64), device=dev, dtype=torch.float32)
    D, H_ny, W_nx = int(z_t.numel()), int(y_t.numel()), int(x_t.numel())
    yy, xx = torch.meshgrid(y_t, x_t, indexing="ij")  # (H, W)
    fov_xy = (xx * xx + yy * yy) <= (float(fov_check_radius_mm) ** 2)

    col0 = float(col_rad[0])
    row0 = float(row_mm[0])
    inv_u_span = 2.0 / max(float(n_cols - 1), 1.0)
    inv_w_span = 2.0 / max(float(n_rows - 1), 1.0)

    out_vol = torch.zeros((D, H_ny, W_nx), device=dev, dtype=torch.float32)
    missing_count = 0
    total_checked = 0

    with torch.inference_mode():
        for z0 in range(0, D, z_chunk_size):
            z1 = min(z0 + z_chunk_size, D)
            z_sub = z_t[z0:z1]  # (Bz,)
            Bz = z1 - z0
            fov_z = z_sub.abs() <= float(fov_check_z_half_mm)
            fov_mask = fov_z[:, None, None] & fov_xy[None, :, :]  # (Bz, H, W)
            has_fov = bool(fov_mask.any())
            fov_vox = int(fov_mask.sum().item()) if has_fov else 0

            acc = torch.zeros((Bz, H_ny, W_nx), device=dev, dtype=torch.float32)
            for v0 in range(0, n_views, view_chunk_size):
                v1 = min(v0 + view_chunk_size, n_views)
                Bv = v1 - v0
                ph = phi_all[v0:v1, None, None]  # (Bv, 1, 1)
                zs = zs_all[v0:v1, None, None]   # (Bv, 1, 1)
                cp, sp = torch.cos(ph), torch.sin(ph)

                v_star = sod - xx[None] * cp - yy[None] * sp     # (Bv, H, W)
                u_star = -xx[None] * sp + yy[None] * cp          # (Bv, H, W)
                alpha_s = torch.atan2(u_star, v_star)            # (Bv, H, W)
                l2 = v_star * v_star + u_star * u_star           # (Bv, H, W)
                inv_l = torch.rsqrt(torch.clamp(l2, min=1e-6))   # (Bv, H, W)

                # Project onto cylindrical detector row w_s: (Bv, Bz, H, W)
                dz_rel = z_sub[None, :, None, None] - zs[:, None, :, :]
                w_s = (sdd * inv_l[:, None, :, :]) * dz_rel

                a_idx = (alpha_s - col0) / du_rad                # (Bv, H, W)
                w_idx = (w_s - row0) / dw_mm                     # (Bv, Bz, H, W)
                valid_xy = (v_star > 0.0) & (a_idx >= 0.0) & (a_idx <= float(n_cols - 1))
                valid = valid_xy[:, None, :, :] & (w_idx >= 0.0) & (w_idx <= float(n_rows - 1))

                if has_fov:
                    total_checked += Bv * fov_vox
                    missing_count += int(((~valid) & fov_mask[None]).sum().item())

                a_norm = (a_idx * inv_u_span - 1.0)[:, None, :, :].expand(Bv, Bz, H_ny, W_nx)
                w_norm = w_idx * inv_w_span - 1.0
                grid = torch.stack([a_norm, w_norm], dim=-1).reshape(Bv, Bz * H_ny, W_nx, 2)
                det = g_filt[v0:v1].unsqueeze(1)  # (Bv, 1, V, U)
                sampled = F.grid_sample(
                    det, grid, mode="bilinear", padding_mode="zeros", align_corners=True
                ).reshape(Bv, Bz, H_ny, W_nx)

                # Full 360-deg redundancy weight 0.5 * delta_s / L_xy^2
                wt = (0.5 * delta_s) / torch.clamp(l2, min=1e-6)
                acc += torch.where(valid, sampled * wt[:, None, :, :], torch.zeros_like(sampled)).sum(dim=0)

            out_vol[z0:z1] = acc

    missing_frac = float(missing_count / max(total_checked, 1))
    return out_vol.detach().cpu().numpy().astype(np.float32), missing_frac


def reconstruct_parker_fdk(
    sinogram: np.ndarray | torch.Tensor,
    geometry: SimpleNamespace,
    *,
    device: torch.device | str = "cpu",
    window: str = "shepp-logan",
    gamma_m_deg: float = 12.5,
    z_chunk_size: int = 8,
) -> tuple[np.ndarray, float]:
    """Secondary non-gating diagnostic: Parker short-scan curved-detector helical FDK."""
    dev = torch.device(device)
    sino = torch.as_tensor(sinogram, device=dev, dtype=torch.float32)  # (N_views, V, U)
    n_views, n_rows, n_cols = sino.shape
    sod = float(geometry.sod)
    sdd = float(geometry.sdd)
    pitch_mm = float(geometry.pitch_per_turn_orig)
    turn_z = pitch_mm / (2.0 * math.pi)
    delta_s = abs(float(geometry.delta_s))
    col_rad = np.asarray(geometry.col_coords, dtype=np.float64)
    row_mm = np.asarray(geometry.row_coords, dtype=np.float64)
    du_rad = float(geometry.detector_psize_u)
    dw_mm = float(geometry.detector_psize_w)
    phi_all = torch.as_tensor(
        np.asarray(geometry.source_pos, dtype=np.float64) + float(geometry.lambda_0),
        device=dev,
        dtype=torch.float32,
    )
    zs_all = torch.as_tensor(
        np.asarray(geometry.gantry_movements, dtype=np.float64) + float(geometry.gantry_begin_z),
        device=dev,
        dtype=torch.float32,
    )

    # Kak & Slaney curved-detector spatial Ram-Lak kernel (zero DC bias)
    n_fft = 1 << math.ceil(math.log2(max(2 * n_cols, 16)))
    n = np.arange(n_fft, dtype=np.float64)
    k = np.where(n <= n_fft // 2, n, n - n_fft)
    h = np.zeros(n_fft, dtype=np.float64)
    h[0] = 1.0 / (4.0 * du_rad * du_rad)
    odd = (np.abs(k) % 2) == 1
    h[odd] = -1.0 / ((np.pi * np.sin(k[odd] * du_rad)) ** 2)
    h_freq = np.fft.rfft(h).real * du_rad
    freqs = np.fft.rfftfreq(n_fft, d=du_rad)
    u = freqs / (0.5 / du_rad)
    w_name = window.lower().replace("_", "-")
    if w_name == "shepp-logan":
        apod = np.sinc(0.5 * u)
    elif w_name == "hann":
        apod = 0.5 * (1.0 + np.cos(np.pi * u))
    else:
        apod = np.ones_like(u)
    ramp_resp = torch.as_tensor((h_freq * apod).astype(np.float32), device=dev)

    alpha_t = torch.as_tensor(col_rad, device=dev, dtype=torch.float32)  # (U,)
    w_t = torch.as_tensor(row_mm, device=dev, dtype=torch.float32)  # (V,)
    pre_w = sod * torch.cos(alpha_t[None, :]) * (sdd / torch.sqrt(sdd * sdd + w_t[:, None] ** 2))
    sino_pre = sino * pre_w[None, :, :]

    x_t = torch.as_tensor(np.asarray(geometry.x_coord, dtype=np.float64), device=dev, dtype=torch.float32)
    y_t = torch.as_tensor(np.asarray(geometry.y_coord, dtype=np.float64), device=dev, dtype=torch.float32)
    z_t = torch.as_tensor(np.asarray(geometry.z_coord, dtype=np.float64), device=dev, dtype=torch.float32)
    D, H, W = int(z_t.numel()), int(y_t.numel()), int(x_t.numel())
    yy, xx = torch.meshgrid(y_t, x_t, indexing="ij")
    fov_xy = (xx * xx + yy * yy) <= (90.0 ** 2)

    gamma_m = math.radians(gamma_m_deg)
    half_scan = 0.5 * math.pi + gamma_m
    t3 = math.pi + 2.0 * gamma_m
    out_vol = torch.zeros((D, H, W), device=dev, dtype=torch.float32)
    missing = 0
    total_checked = 0

    for zi in range(D):
        z_val = float(z_t[zi].item())
        phi_c = float((z_val - float(zs_all[0].item())) / turn_z + float(phi_all[0].item()))
        v_mask = (phi_all >= phi_c - half_scan) & (phi_all <= phi_c + half_scan)
        idx = torch.nonzero(v_mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            missing += int(fov_xy.sum().item())
            total_checked += int(fov_xy.sum().item())
            continue
        phi_sub = phi_all[idx]
        zs_sub = zs_all[idx]
        beta_rel = phi_sub - (phi_c - half_scan)  # (M,) in [0, pi + 2*gamma_m]

        # Exact pre-filter Parker weights in sinogram space (CCW conjugate: beta + pi - 2*alpha, -alpha)
        br_2d = beta_rel[:, None]
        al_2d = alpha_t[None, :]
        t1 = 2.0 * (gamma_m + al_2d)
        t2 = math.pi + 2.0 * al_2d
        w_p = torch.ones((int(idx.numel()), n_cols), device=dev, dtype=torch.float32)
        m1 = (br_2d >= 0.0) & (br_2d < t1)
        m3 = (br_2d > t2) & (br_2d <= t3)
        w_p = torch.where(m1, torch.sin(0.25 * math.pi * br_2d / torch.clamp(gamma_m + al_2d, min=1e-4)) ** 2, w_p)
        w_p = torch.where(
            m3,
            torch.sin(0.25 * math.pi * (t3 - br_2d) / torch.clamp(gamma_m - al_2d, min=1e-4)) ** 2,
            w_p,
        )
        w_p = torch.where((br_2d < 0.0) | (br_2d > t3), torch.zeros_like(w_p), w_p)

        # Apply Parker weights before 1D curved-detector ramp filter
        sino_slice = sino_pre[idx] * w_p[:, None, :]
        spec = torch.fft.rfft(sino_slice, n=n_fft, dim=-1)
        g_filt = torch.fft.irfft(spec * ramp_resp[None, None, :], n=n_fft, dim=-1)[..., :n_cols]

        acc = torch.zeros((H, W), device=dev, dtype=torch.float32)
        for c0 in range(0, int(idx.numel()), 64):
            c1 = min(c0 + 64, int(idx.numel()))
            ph = phi_sub[c0:c1, None, None]
            zs = zs_sub[c0:c1, None, None]
            cp, sp = torch.cos(ph), torch.sin(ph)
            v_star = sod - xx[None] * cp - yy[None] * sp
            u_star = -xx[None] * sp + yy[None] * cp
            alpha_s = torch.atan2(u_star, v_star)
            l2 = v_star * v_star + u_star * u_star
            w_s = (sdd / torch.sqrt(l2)) * (z_val - zs)

            a_idx = (alpha_s - float(col_rad[0])) / du_rad
            w_idx = (w_s - float(row_mm[0])) / dw_mm
            valid = (
                (v_star > 0.0)
                & (a_idx >= 0.0)
                & (a_idx <= float(n_cols - 1))
                & (w_idx >= 0.0)
                & (w_idx <= float(n_rows - 1))
            )
            if abs(z_val) <= 24.0:
                total_checked += int(fov_xy.sum().item()) * (c1 - c0)
                missing += int(((~valid) & fov_xy[None]).sum().item())

            a_norm = 2.0 * a_idx / max(n_cols - 1, 1) - 1.0
            w_norm = 2.0 * w_idx / max(n_rows - 1, 1) - 1.0
            grid = torch.stack([a_norm, w_norm], dim=-1)
            det = g_filt[c0:c1].unsqueeze(1)
            sampled = F.grid_sample(det, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0]
            acc += torch.where(valid, sampled * (delta_s / l2), torch.zeros_like(sampled)).sum(dim=0)

        out_vol[zi] = acc

    return out_vol.detach().cpu().numpy().astype(np.float32), float(missing / max(total_checked, 1))
