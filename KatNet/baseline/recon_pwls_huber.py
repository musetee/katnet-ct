"""Helical PWLS-Huber model-based iterative reconstruction with a selectable projection pair.

Minimizes the convex penalized weighted least-squares objective in attenuation (mm^-1):

    Phi(mu) = 0.5 * || W^(1/2) (A mu - g) ||_2^2
            + beta * sum_j sum_{d in {z,y,x}} omega_d * psi_delta(mu_j - mu_{j + e_d})

* A / A^T: the helical cone-beam projector shared with SIRT and CGLS
  (or any linear operator for the NumPy solver).
* W: inverse-variance transmission weights w_i ~ exp(-g_i), mean 1, or uniform.
* psi_delta: Huber potential (quadratic below delta, linear above), with
  anisotropic spacing weights omega_d = dx / d_axis.

Optimizer: preconditioned nonlinear conjugate gradient (Polak-Ribiere+, descent
restart) with the separable quadratic surrogate diagonal preconditioner
D_j = [A^T W A 1]_j + 4 beta sum_d omega_d and an exact 1-D Newton line search
that needs no extra projections. The regularizer follows Thibault et al.,
Med. Phys. 34(11), 2007.

Run on Mayo projection data (WFBP warm start by default)::

    python -m KatNet.baseline.recon_pwls_huber --proj-folder <case>/projection \
        --img-folder <case>/image --output-dir outputs/pwls_huber
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def compute_statistical_weights(
    sinogram: np.ndarray,
    *,
    tube_current_ma: Sequence[float] | np.ndarray | None = None,
    mode: str = "transmission",
    min_weight: float = 1e-4,
) -> np.ndarray:
    """Compute dimensionless inverse-variance Poisson weights normalized to mean 1.0.

    Under Beer-Lambert transmission statistics, Var(g_i) ~ 1 / (I_k * exp(-g_i)),
    so Fisher-information weights are proportional to I_k * exp(-max(g_i, 0)).
    """
    sino = np.asarray(sinogram, dtype=np.float32)
    if sino.ndim != 3:
        raise ValueError(f"Expected 3D sinogram (views, rows, cols), got shape {sino.shape}.")
    if mode == "uniform":
        return np.ones_like(sino, dtype=np.float32)
    if mode != "transmission":
        raise ValueError(f"Unsupported statistical weight mode: {mode!r}.")

    g_pos = np.maximum(sino, np.float32(0.0))
    w = np.exp(-np.minimum(g_pos, np.float32(12.0))).astype(np.float32)
    if tube_current_ma is not None:
        ma = np.asarray(tube_current_ma, dtype=np.float32)
        if ma.ndim != 1 or ma.shape[0] != sino.shape[0]:
            raise ValueError("tube_current_ma length must match number of projection views.")
        if np.all(np.isfinite(ma)) and float(np.mean(ma)) > 0.0:
            w *= (np.maximum(ma, np.float32(1e-3)) / np.float32(np.mean(ma)))[:, None, None]
    w = np.clip(w, np.float32(min_weight), np.float32(1e3))
    mean_w = float(np.mean(w))
    if mean_w <= 0.0 or not math.isfinite(mean_w):
        raise ValueError("Computed non-positive statistical weights.")
    return (w / np.float32(mean_w)).astype(np.float32)


def _huber_energy_and_grad_np(
    mu: np.ndarray,
    delta: float,
    weights_zyx: tuple[float, float, float],
) -> tuple[float, np.ndarray]:
    """3D 6-neighbor Huber prior energy and gradient in mm^-1 (NumPy float64)."""
    energy = 0.0
    grad = np.zeros_like(mu, dtype=np.float64)
    d = float(delta)
    for axis, w_ax in enumerate(weights_zyx):
        if mu.shape[axis] < 2 or w_ax <= 0.0:
            continue
        sl_hi = [slice(None)] * 3
        sl_lo = [slice(None)] * 3
        sl_hi[axis] = slice(1, None)
        sl_lo[axis] = slice(0, -1)
        diff = mu[tuple(sl_hi)] - mu[tuple(sl_lo)]
        ad = np.abs(diff)
        quad = ad <= d
        psi = np.where(quad, 0.5 * diff * diff, d * (ad - 0.5 * d))
        energy += float(w_ax) * float(np.sum(psi))
        dpsi = np.clip(diff, -d, d) * float(w_ax)
        grad[tuple(sl_hi)] += dpsi
        grad[tuple(sl_lo)] -= dpsi
    return energy, grad


def _huber_line_search_1d_np(
    mu: np.ndarray,
    direction: np.ndarray,
    r_cur: np.ndarray,
    q_dir: np.ndarray,
    w_sino: np.ndarray,
    beta: float,
    delta: float,
    weights_zyx: tuple[float, float, float],
    n_newton: int = 5,
) -> float:
    """Exact 1D Newton-Raphson minimization of Phi(mu + alpha * d) with zero extra A*d calls."""
    # Data term: 0.5 * ||W^(1/2)(r_cur + alpha * q_dir)||^2
    # d/dalpha = <w * q, r> + alpha * <w * q, q>
    wq = w_sino * q_dir
    data_g0 = float(np.sum(wq * r_cur))
    data_h0 = float(np.sum(wq * q_dir))

    if beta <= 0.0:
        return -data_g0 / max(data_h0, 1e-30)

    # Precompute finite differences of mu and direction along active axes
    diffs_mu = []
    diffs_d = []
    for axis, w_ax in enumerate(weights_zyx):
        if mu.shape[axis] < 2 or w_ax <= 0.0:
            continue
        sl_hi = [slice(None)] * 3
        sl_lo = [slice(None)] * 3
        sl_hi[axis] = slice(1, None)
        sl_lo[axis] = slice(0, -1)
        diffs_mu.append((float(w_ax), mu[tuple(sl_hi)] - mu[tuple(sl_lo)]))
        diffs_d.append(direction[tuple(sl_hi)] - direction[tuple(sl_lo)])

    d_thr = float(delta)
    alpha = 0.0
    for _ in range(n_newton):
        g1 = data_g0 + alpha * data_h0
        h1 = data_h0
        for (w_ax, dm), dd in zip(diffs_mu, diffs_d):
            t = dm + alpha * dd
            at = np.abs(t)
            slope = np.clip(t, -d_thr, d_thr)
            curv = np.where(at <= d_thr, 1.0, 0.0)
            g1 += beta * w_ax * float(np.sum(slope * dd))
            h1 += beta * w_ax * float(np.sum(curv * dd * dd))
        if h1 <= 1e-30:
            break
        step = -g1 / h1
        alpha += step
        if abs(step) <= 1e-12 * max(1.0, abs(alpha)):
            break
    return float(alpha)


def solve_pwls_huber_numpy(
    forward_op: Callable[[np.ndarray], np.ndarray],
    adjoint_op: Callable[[np.ndarray], np.ndarray],
    sinogram: np.ndarray,
    vol_shape: tuple[int, int, int],
    *,
    weights: np.ndarray | None = None,
    beta: float = 0.0,
    delta_mm_inv: float = 3.0e-4,
    voxel_zyx_mm: tuple[float, float, float] = (0.75, 0.75, 0.75),
    iterations: int = 30,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic float64 CPU PWLS-Huber solver via SQS-Preconditioned Nonlinear CG.

    Algebraically reduces to Preconditioned CGLS when beta == 0 and weights == 1.
    """
    t0 = time.perf_counter()
    g_meas = np.asarray(sinogram, dtype=np.float64)
    w_sino = np.ones_like(g_meas, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    dx_ref = float(voxel_zyx_mm[2])
    weights_zyx = (
        dx_ref / max(float(voxel_zyx_mm[0]), 1e-9),
        dx_ref / max(float(voxel_zyx_mm[1]), 1e-9),
        dx_ref / max(float(voxel_zyx_mm[2]), 1e-9),
    )

    mu = np.zeros(vol_shape, dtype=np.float64) if x0 is None else np.asarray(x0, dtype=np.float64).copy()

    # Exact diagonal SQS preconditioner D = A^T W (A 1) + 4 * beta * sum_d omega_d
    ones_vol = np.ones(vol_shape, dtype=np.float64)
    a_ones = np.asarray(forward_op(ones_vol), dtype=np.float64)
    diag_data = np.asarray(adjoint_op(w_sino * a_ones), dtype=np.float64)
    diag_prior = 4.0 * float(beta) * sum(weights_zyx)
    inv_diag = 1.0 / np.maximum(diag_data + diag_prior, 1e-8)

    # Initial residual and gradient
    a_mu = np.asarray(forward_op(mu), dtype=np.float64)
    r = a_mu - g_meas
    meas_norm = max(float(np.linalg.norm(g_meas)), 1e-30)

    obj_hist: list[float] = []
    data_hist: list[float] = []
    prior_hist: list[float] = []
    res_hist: list[float] = []
    monotonic_steps = 0

    def _eval_obj_and_grad(cur_mu: np.ndarray, cur_r: np.ndarray) -> tuple[float, float, float, np.ndarray]:
        data_e = 0.5 * float(np.sum(w_sino * cur_r * cur_r))
        grad = np.asarray(adjoint_op(w_sino * cur_r), dtype=np.float64)
        if beta > 0.0:
            prior_e, g_prior = _huber_energy_and_grad_np(cur_mu, delta_mm_inv, weights_zyx)
            prior_e *= float(beta)
            grad = grad + float(beta) * g_prior
        else:
            prior_e = 0.0
        return data_e + prior_e, data_e, prior_e, grad

    obj_cur, data_cur, prior_cur, grad_cur = _eval_obj_and_grad(mu, r)
    obj_hist.append(obj_cur)
    data_hist.append(data_cur)
    prior_hist.append(prior_cur)
    res_hist.append(float(np.linalg.norm(r)) / meas_norm)

    z_cur = -inv_diag * grad_cur
    d_cur = z_cur.copy()
    gz_prev = float(np.sum(grad_cur * (-z_cur)))

    for it in range(1, int(iterations) + 1):
        if float(np.linalg.norm(grad_cur)) <= 1e-14:
            break
        q = np.asarray(forward_op(d_cur), dtype=np.float64)
        alpha = _huber_line_search_1d_np(
            mu, d_cur, r, q, w_sino, float(beta), float(delta_mm_inv), weights_zyx
        )
        if not math.isfinite(alpha) or alpha <= 0.0:
            # Reset to steepest preconditioned descent if conjugate direction lost descent
            d_cur = z_cur.copy()
            q = np.asarray(forward_op(d_cur), dtype=np.float64)
            alpha = _huber_line_search_1d_np(
                mu, d_cur, r, q, w_sino, float(beta), float(delta_mm_inv), weights_zyx
            )
            if not math.isfinite(alpha) or alpha <= 0.0:
                break

        mu_next = mu + alpha * d_cur
        r_next = r + alpha * q
        if it % 15 == 0:
            r_next = np.asarray(forward_op(mu_next), dtype=np.float64) - g_meas

        obj_next, data_next, prior_next, grad_next = _eval_obj_and_grad(mu_next, r_next)
        if obj_next <= obj_cur + 1e-12 * max(1.0, abs(obj_cur)):
            monotonic_steps += 1
        mu, r = mu_next, r_next
        obj_cur, data_cur, prior_cur = obj_next, data_next, prior_next
        obj_hist.append(obj_cur)
        data_hist.append(data_cur)
        prior_hist.append(prior_cur)
        res_hist.append(float(np.linalg.norm(r)) / meas_norm)

        z_next = -inv_diag * grad_next
        # Polak-Ribiere+ conjugate update with automatic descent restart
        y_diff = grad_next - grad_cur
        gamma_pr = max(0.0, float(np.sum((-z_next) * y_diff)) / max(gz_prev, 1e-30))
        d_cand = z_next + gamma_pr * d_cur
        if float(np.sum(d_cand * grad_next)) >= 0.0:
            d_cand = z_next.copy()
        d_cur = d_cand
        grad_cur = grad_next
        z_cur = z_next
        gz_prev = float(np.sum(grad_cur * (-z_cur)))

    wall_s = time.perf_counter() - t0
    info = {
        "iterations_completed": len(obj_hist) - 1,
        "monotonic_steps": int(monotonic_steps),
        "initial_objective": float(obj_hist[0]),
        "final_objective": float(obj_hist[-1]),
        "final_data_fidelity": float(data_hist[-1]),
        "final_prior_energy": float(prior_hist[-1]),
        "final_relative_residual": float(res_hist[-1]),
        "objective_history": [float(x) for x in obj_hist],
        "relative_residual_history": [float(x) for x in res_hist],
        "beta": float(beta),
        "delta_mm_inv": float(delta_mm_inv),
        "wall_sec": float(wall_s),
    }
    return mu.astype(np.float32), info


def _signed_span(coords: np.ndarray) -> float:
    """``coords[-1] - coords[0]`` kept away from zero with its sign, so descending axes
    (e.g. slice positions running head to foot) map to grid_sample coordinates correctly."""
    span = float(coords[-1] - coords[0])
    return span if abs(span) > 1e-6 else math.copysign(1e-6, span)


def _warm_start_on_solver_grid(
    x0_target_grid: np.ndarray,
    z_orig: np.ndarray,
    y_orig: np.ndarray,
    x_orig: np.ndarray,
    grid_shape: tuple[int, int, int],
    grid_center: tuple[float, float, float],
    grid_step: float,
    device: Any,
):
    """Resample a target-grid warm start (z, y, x) onto the larger padded solver grid.

    Solver voxels outside the target FOV are set to zero (``padding_mode="zeros"``).
    ``border`` padding would smear the reconstruction edge ring (body/table at a small
    clinical FOV) over the whole padding, injecting spurious attenuation mass that the
    transmission-weighted PWLS iterations cannot remove.
    """
    import torch
    import torch.nn.functional as F

    Dz, Hy, Wx = map(int, grid_shape)
    cx, cy, cz = (float(c) for c in grid_center)
    z_s = cz + grid_step * (np.arange(Dz, dtype=np.float64) - 0.5 * (Dz - 1))
    y_s = cy + grid_step * (np.arange(Hy, dtype=np.float64) - 0.5 * (Hy - 1))
    x_s = cx + grid_step * (np.arange(Wx, dtype=np.float64) - 0.5 * (Wx - 1))
    z_o, y_o, x_o = (np.asarray(c, dtype=np.float64) for c in (z_orig, y_orig, x_orig))
    zt = torch.as_tensor(2.0 * (z_s - z_o[0]) / _signed_span(z_o) - 1.0, device=device, dtype=torch.float32)
    yt = torch.as_tensor(2.0 * (y_s - y_o[0]) / _signed_span(y_o) - 1.0, device=device, dtype=torch.float32)
    xt = torch.as_tensor(2.0 * (x_s - x_o[0]) / _signed_span(x_o) - 1.0, device=device, dtype=torch.float32)
    zz, yy, xx = torch.meshgrid(zt, yt, xt, indexing="ij")
    sg = torch.stack([xx, yy, zz], dim=-1)[None]
    x0_t = torch.as_tensor(np.asarray(x0_target_grid), device=device, dtype=torch.float32)[None, None]
    return F.grid_sample(x0_t, sg, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0].contiguous()


def reconstruct_pwls_huber_diffct(
    sinogram: np.ndarray,
    geometry: SimpleNamespace,
    parser: SimpleNamespace,
    *,
    weights: np.ndarray | None = None,
    device: str = "cuda",
    iterations: int = 40,
    beta: float = 1.0e4,
    beta_rel: float | None = None,
    delta_mm_inv: float = 2.905e-4,  # ~15 HU at 70 keV water attenuation (0.019369 mm^-1)
    pad_z_half_mm: float | None = None,
    projector: str = "diffct",
    padded: bool = True,
    apply_ffs: bool = True,
    step_scale: float = 1.0,
    x0_target_grid: np.ndarray | None = None,
    rel_obj_tol: float | None = None,
    min_iters: int = 5,
    iter_callback: Callable[[int, np.ndarray], float | None] | None = None,
    callback_iters: set[int] | None = None,
    select_best_callback: bool = False,
    early_stop_patience: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """GPU-accelerated 3D Helical Cone-Beam PWLS-Huber MBIR with diffct or CTorch.

    Operates strictly in linear attenuation space (mm^-1) on the exact same
    full-skull z-padded cubic solver grid as diffct CGLS, returning the volume
    resampled onto (geometry.z_coord, geometry.y_coord, geometry.x_coord).

    ``pad_z_half_mm=None`` (default) builds the z range from the scan itself, as CGLS
    does: the image slices plus the rays' axial reach. A number instead centres the
    z range on z = 0 and widens it to at least +/- that many mm, which only suits
    phantoms centred on the origin (head phantom studies used 115 mm).
    """
    import torch
    import torch.nn.functional as F
    from KatNet.baseline.recon_sirt import build_projector, solver_grid, validate_projector

    t0 = time.perf_counter()
    validate_projector(projector)
    dev = torch.device(device)
    if projector == "ctorch":
        from KatNet.baseline.ctorch_pair import require_ctorch, validate_measurements

        validate_measurements(sinogram, geometry, weights)
        require_ctorch(dev)
    backend = "auto" if dev.type == "cuda" else "torch"
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # Cubic solver grid; the z range comes from the scan unless pad_z_half_mm is given
    geom_for_grid = SimpleNamespace(**vars(geometry))
    z_orig = np.asarray(geometry.z_coord, dtype=np.float64)
    dx = float(geometry.phantom_voxel_size_xy) * float(step_scale)
    if step_scale != 1.0:
        geom_for_grid.x_coord = np.arange(
            float(geometry.x_coord[0]), float(geometry.x_coord[-1]) + 0.5 * dx, dx, dtype=np.float32
        )
        geom_for_grid.y_coord = np.arange(
            float(geometry.y_coord[0]), float(geometry.y_coord[-1]) + 0.5 * dx, dx, dtype=np.float32
        )
        geom_for_grid.phantom_voxel_size_xy = dx
    if pad_z_half_mm is not None:
        z_lo = min(float(z_orig.min()), -float(pad_z_half_mm))
        z_hi = max(float(z_orig.max()), +float(pad_z_half_mm))
        n_z_ext = int(math.ceil((z_hi - z_lo) / dx)) + 1
        if n_z_ext % 2 == 0:
            n_z_ext += 1
        geom_for_grid.z_coord = (dx * (np.arange(n_z_ext, dtype=np.float64) - 0.5 * (n_z_ext - 1))).astype(np.float32)
        geom_for_grid.phantom_voxel_size_z = dx

    grid = solver_grid(geom_for_grid, padded=bool(padded))
    proj = build_projector(
        geometry,
        parser,
        tuple(grid.shape),
        float(grid.step),
        np.asarray(grid.center, dtype=np.float64),
        dev,
        apply_ffs=bool(apply_ffs),
        projector=projector,
        **({"backend": backend} if projector == "diffct" else {}),
    )

    # Both projectors expect (N_views, cols, rows)
    g_cr = torch.as_tensor(sinogram, device=dev, dtype=torch.float32).transpose(-2, -1).contiguous()
    w_cr: torch.Tensor | None = (
        None
        if weights is None
        else torch.as_tensor(weights, device=dev, dtype=torch.float32).transpose(-2, -1).contiguous()
    )
    meas_norm = max(float(torch.linalg.vector_norm(g_cr).item()), 1e-30)

    def _dot_sino_f64(a: torch.Tensor, b: torch.Tensor, w: torch.Tensor | None = None, chunk: int = 512) -> float:
        """Exact float64 inner product <a, w * b> in bounded view chunks (avoids multi-GiB temporaries and float32 cancellation)."""
        acc = 0.0
        nv = int(a.shape[0])
        for v0 in range(0, nv, chunk):
            v1 = min(v0 + chunk, nv)
            prod = a[v0:v1].to(torch.float64) * b[v0:v1].to(torch.float64)
            if w is not None:
                prod = prod * w[v0:v1].to(torch.float64)
            acc += float(prod.sum().item())
        return acc

    def _ensure_driver_vram() -> None:
        """Return PyTorch's cached blocks to the driver before each projector call.

        diffct sizes its execution plan from the driver's free memory, which does not count
        blocks PyTorch keeps cached; on full clinical scans (2 GB per sinogram buffer) those
        cached blocks alone can leave diffct no room. Memory handling only: no numerical effect.
        """
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    def _fwd(v: torch.Tensor) -> torch.Tensor:
        _ensure_driver_vram()
        return proj.project(v)

    def _adj(s: torch.Tensor) -> torch.Tensor:
        _ensure_driver_vram()
        return proj.backproject(s)

    beta_f = float(beta)
    delta_f = float(delta_mm_inv)

    def _huber_energy_grad(v: torch.Tensor) -> tuple[float, torch.Tensor]:
        grad = torch.zeros_like(v)
        energy = 0.0
        for dim in (0, 1, 2):
            if v.shape[dim] < 2:
                continue
            diff = torch.diff(v, dim=dim)
            ad = diff.abs()
            psi = torch.where(ad <= delta_f, 0.5 * diff * diff, delta_f * (ad - 0.5 * delta_f))
            energy += float(psi.sum(dtype=torch.float64).item())
            dpsi = diff.clamp(-delta_f, delta_f)
            if dim == 0:
                grad[1:] += dpsi
                grad[:-1] -= dpsi
            elif dim == 1:
                grad[:, 1:] += dpsi
                grad[:, :-1] -= dpsi
            else:
                grad[:, :, 1:] += dpsi
                grad[:, :, :-1] -= dpsi
        return energy, grad

    def _line_search_1d(
        v: torch.Tensor,
        d_vec: torch.Tensor,
        r_cur: torch.Tensor,
        q_vec: torch.Tensor,
        n_newton: int = 5,
    ) -> float:
        data_g0 = _dot_sino_f64(q_vec, r_cur, w_cr)
        data_h0 = _dot_sino_f64(q_vec, q_vec, w_cr)
        if beta_f <= 0.0:
            return -data_g0 / max(data_h0, 1e-30)
        diffs_v = [torch.diff(v, dim=dim) for dim in (0, 1, 2) if v.shape[dim] >= 2]
        diffs_d = [torch.diff(d_vec, dim=dim) for dim in (0, 1, 2) if v.shape[dim] >= 2]
        alpha = 0.0
        for _ in range(n_newton):
            g1 = data_g0 + alpha * data_h0
            h1 = data_h0
            for dv, dd in zip(diffs_v, diffs_d):
                t = dv + alpha * dd
                slope = t.clamp(-delta_f, delta_f)
                curv = (t.abs() <= delta_f).to(torch.float32)
                g1 += beta_f * float(torch.sum(slope * dd, dtype=torch.float64).item())
                h1 += beta_f * float(torch.sum(curv * dd * dd, dtype=torch.float64).item())
            if h1 <= 1e-30:
                break
            step = -g1 / h1
            alpha += step
            if abs(step) <= 1e-9 * max(1.0, abs(alpha)):
                break
        return float(alpha)

    with torch.inference_mode():
        # Exact SQS diagonal preconditioner (1 forward + 1 backprojection)
        ones_v = torch.ones(tuple(grid.shape), device=dev, dtype=torch.float32)
        fwd_ones = _fwd(ones_v)
        if w_cr is not None:
            fwd_ones.mul_(w_cr)
        diag_data = _adj(fwd_ones)
        del fwd_ones
        pos_diag = diag_data[diag_data > 1e-6]
        median_diag_data = float(torch.median(pos_diag).item()) if pos_diag.numel() > 0 else 1.0
        if beta_rel is not None:
            beta_f = float(beta_rel) * median_diag_data / 12.0
        diag_prior = 12.0 * beta_f  # cubic grid: 4 * beta * (1 + 1 + 1)
        inv_diag = 1.0 / torch.clamp(diag_data + diag_prior, min=1e-6)
        del ones_v, diag_data, pos_diag

        mu = torch.zeros(tuple(grid.shape), device=dev, dtype=torch.float32)
        if x0_target_grid is not None:
            # Optional warm-start resampled onto solver grid (zero outside the target FOV)
            mu = _warm_start_on_solver_grid(
                x0_target_grid, z_orig, geometry.y_coord, geometry.x_coord,
                tuple(map(int, grid.shape)), tuple(map(float, grid.center)), float(grid.step), dev,
            )

        r = (_fwd(mu) - g_cr) if x0_target_grid is not None else (-g_cr.clone())

        def _eval_obj_grad(cur_mu: torch.Tensor, cur_r: torch.Tensor) -> tuple[float, float, float, torch.Tensor]:
            data_e = 0.5 * _dot_sino_f64(cur_r, cur_r, w_cr)
            if w_cr is None:
                grad = _adj(cur_r)
            else:
                wr = w_cr * cur_r
                grad = _adj(wr)
                del wr
            if beta_f > 0.0:
                pe, gp = _huber_energy_grad(cur_mu)
                prior_e = beta_f * pe
                grad = grad + beta_f * gp
            else:
                prior_e = 0.0
            return data_e + prior_e, data_e, prior_e, grad

        # Precompute target-grid resampling stencil once (reused by optional convergence callback)
        dz_s = float(grid.step)
        cz, cy, cx = float(grid.center[2]), float(grid.center[1]), float(grid.center[0])
        Dz, Hy, Wx = map(int, grid.shape)
        z_s = cz + dz_s * (np.arange(Dz, dtype=np.float64) - 0.5 * (Dz - 1))
        y_s = cy + dz_s * (np.arange(Hy, dtype=np.float64) - 0.5 * (Hy - 1))
        x_s = cx + dz_s * (np.arange(Wx, dtype=np.float64) - 0.5 * (Wx - 1))
        zt = torch.as_tensor(2.0 * (z_orig - z_s[0]) / max(z_s[-1] - z_s[0], 1e-6) - 1.0, device=dev, dtype=torch.float32)
        yt = torch.as_tensor(2.0 * (np.asarray(geometry.y_coord, dtype=np.float64) - y_s[0]) / max(y_s[-1] - y_s[0], 1e-6) - 1.0, device=dev, dtype=torch.float32)
        xt = torch.as_tensor(2.0 * (np.asarray(geometry.x_coord, dtype=np.float64) - x_s[0]) / max(x_s[-1] - x_s[0], 1e-6) - 1.0, device=dev, dtype=torch.float32)
        zz, yy, xx = torch.meshgrid(zt, yt, xt, indexing="ij")
        samp_grid = torch.stack([xx, yy, zz], dim=-1)[None]

        def _resample_target(v: torch.Tensor) -> np.ndarray:
            return F.grid_sample(
                v[None, None], samp_grid, mode="bilinear", padding_mode="border", align_corners=True
            )[0, 0].detach().cpu().numpy().astype(np.float32)

        obj_cur, data_cur, prior_cur, grad_cur = _eval_obj_grad(mu, r)
        obj_hist = [obj_cur]
        data_hist = [data_cur]
        prior_hist = [prior_cur]
        res_hist = [float(torch.linalg.vector_norm(r).item()) / meas_norm]
        rel_obj_change_hist: list[float] = []
        callback_hist: dict[int, float] = {}
        best_iter: int | None = None
        best_cb_val: float = float("inf")
        best_vol_np: np.ndarray | None = None
        no_improve_streak = 0
        converged_by_tol = False
        monotonic_steps = 0

        z_cur = -inv_diag * grad_cur
        d_cur = z_cur.clone()
        gz_prev = float(torch.sum(grad_cur * (-z_cur), dtype=torch.float64).item())

        for it in range(1, int(iterations) + 1):
            q = _fwd(d_cur)
            alpha = _line_search_1d(mu, d_cur, r, q)
            if not math.isfinite(alpha) or alpha <= 0.0:
                del q
                d_cur = z_cur.clone()
                q = _fwd(d_cur)
                alpha = _line_search_1d(mu, d_cur, r, q)
                if not math.isfinite(alpha) or alpha <= 0.0:
                    del q
                    break

            mu_next = mu + float(alpha) * d_cur
            if it % 15 == 0:
                del r, q
                r = _fwd(mu_next) - g_cr
            else:
                r.add_(q, alpha=float(alpha))
                del q
            obj_next, data_next, prior_next, grad_next = _eval_obj_grad(mu_next, r)

            # Monotone safeguard: if float32 curvature slightly overshot, halve step once
            if obj_next > obj_cur + 1e-6 * max(1.0, abs(obj_cur)):
                alpha *= 0.5
                mu_next = mu + float(alpha) * d_cur
                del r
                r = _fwd(mu_next) - g_cr
                obj_next, data_next, prior_next, grad_next = _eval_obj_grad(mu_next, r)

            rel_drop = abs(obj_cur - obj_next) / max(abs(obj_cur), 1e-30)
            rel_obj_change_hist.append(float(rel_drop))
            if obj_next <= obj_cur + 1e-6 * max(1.0, abs(obj_cur)):
                monotonic_steps += 1
            mu = mu_next
            obj_cur, data_cur, prior_cur = obj_next, data_next, prior_next
            obj_hist.append(obj_cur)
            data_hist.append(data_cur)
            prior_hist.append(prior_cur)
            res_hist.append(float(torch.linalg.vector_norm(r).item()) / meas_norm)

            if iter_callback is not None and (callback_iters is None or it in callback_iters):
                vol_it = _resample_target(mu)
                cb_val = iter_callback(it, vol_it)
                if cb_val is not None and math.isfinite(float(cb_val)):
                    cb_f = float(cb_val)
                    callback_hist[int(it)] = cb_f
                    if cb_f < best_cb_val:
                        best_cb_val = cb_f
                        best_iter = int(it)
                        no_improve_streak = 0
                        if select_best_callback:
                            best_vol_np = vol_it
                    else:
                        no_improve_streak += 1
                        if early_stop_patience is not None and it >= int(min_iters) and no_improve_streak >= int(early_stop_patience):
                            break

            if rel_obj_tol is not None and it >= int(min_iters) and rel_drop < float(rel_obj_tol):
                converged_by_tol = True
                break

            z_next = -inv_diag * grad_next
            y_diff = grad_next - grad_cur
            gamma_pr = max(0.0, float(torch.sum((-z_next) * y_diff, dtype=torch.float64).item()) / max(gz_prev, 1e-30))
            d_cand = z_next + float(gamma_pr) * d_cur
            if float(torch.sum(d_cand * grad_next, dtype=torch.float64).item()) >= 0.0:
                d_cand = z_next.clone()
            d_cur = d_cand
            grad_cur = grad_next
            z_cur = z_next
            gz_prev = float(torch.sum(grad_cur * (-z_cur), dtype=torch.float64).item())

        vol_out_np = best_vol_np if (select_best_callback and best_vol_np is not None) else _resample_target(mu)

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3) if dev.type == "cuda" else 0.0
    )
    wall_s = time.perf_counter() - t0
    info = {
        "solver": "pwls_huber",
        "backend": projector,
        "ffs_enabled": bool(apply_ffs),
        "solver_shape": list(grid.shape),
        "solver_step_mm": float(grid.step),
        "solver_z_span_mm": [float(z_s[0]), float(z_s[-1])],
        "iterations": int(iterations),
        "iterations_completed": len(obj_hist) - 1,
        "converged_by_tol": bool(converged_by_tol),
        "rel_obj_tol": None if rel_obj_tol is None else float(rel_obj_tol),
        "monotonic_steps": int(monotonic_steps),
        "beta": beta_f,
        "beta_rel": None if beta_rel is None else float(beta_rel),
        "median_diag_data": median_diag_data,
        "delta_mm_inv": delta_f,
        "weighting": "custom" if weights is not None else "uniform",
        "warm_start": x0_target_grid is not None,
        "initial_objective": float(obj_hist[0]),
        "final_objective": float(obj_hist[-1]),
        "final_data_fidelity": float(data_hist[-1]),
        "final_prior_energy": float(prior_hist[-1]),
        "final_relative_residual": float(res_hist[-1]),
        "objective_history": obj_hist,
        "rel_obj_change_history": rel_obj_change_hist,
        "relative_residual_history": res_hist,
        "callback_history": callback_hist,
        "best_iter": best_iter,
        "best_callback_value": None if best_iter is None else float(best_cb_val),
        "wall_sec": float(wall_s),
        "peak_torch_vram_gb": peak_vram_gb,
    }
    return vol_out_np, info


def _build_synthetic_3d_ray_operator(shape: tuple[int, int, int], n_views: int):
    """Exact deterministic multi-angle 3D projection operator for CPU contract/golden tests.

    Maps a (D, H, W) linear attenuation volume (mm^-1) onto (n_views, D, W) line integrals
    using a deterministic sparse trilinear-sampled rotation matrix so A and A^T are exact
    numerical adjoints (<A x, y> == <x, A^T y> to machine precision).
    """
    D, H, W = shape
    angles = np.linspace(0.0, math.pi, n_views, endpoint=False, dtype=np.float64)
    cy = 0.5 * (H - 1)
    cx = 0.5 * (W - 1)
    # Build exact 2D system matrix M of shape (n_views * W, H * W) applied slice-by-slice along D
    rows_m = n_views * W
    cols_m = H * W
    M = np.zeros((rows_m, cols_m), dtype=np.float64)
    s_grid = np.linspace(-0.5 * (H - 1), 0.5 * (H - 1), H, dtype=np.float64)
    u_grid = np.arange(W, dtype=np.float64) - cx
    ds = 1.0
    for vi, ang in enumerate(angles):
        ca, sa = math.cos(ang), math.sin(ang)
        for ui, u in enumerate(u_grid):
            row_idx = vi * W + ui
            for s in s_grid:
                x = cx + u * ca - s * sa
                y = cy + u * sa + s * ca
                if 0.0 <= x <= W - 1.0 and 0.0 <= y <= H - 1.0:
                    x0 = int(math.floor(x))
                    y0 = int(math.floor(y))
                    x1 = min(x0 + 1, W - 1)
                    y1 = min(y0 + 1, H - 1)
                    fx, fy = x - x0, y - y0
                    M[row_idx, y0 * W + x0] += (1.0 - fx) * (1.0 - fy) * ds
                    M[row_idx, y0 * W + x1] += fx * (1.0 - fy) * ds
                    M[row_idx, y1 * W + x0] += (1.0 - fx) * fy * ds
                    M[row_idx, y1 * W + x1] += fx * fy * ds

    def fwd(vol: np.ndarray) -> np.ndarray:
        v = np.asarray(vol, dtype=np.float64)
        out = np.empty((n_views, D, W), dtype=np.float64)
        for zi in range(D):
            p = M @ v[zi].reshape(-1)
            out[:, zi, :] = p.reshape(n_views, W)
        return out

    def adj(sino: np.ndarray) -> np.ndarray:
        s = np.asarray(sino, dtype=np.float64)
        out = np.empty((D, H, W), dtype=np.float64)
        Mt = M.T
        for zi in range(D):
            v = Mt @ s[:, zi, :].reshape(-1)
            out[zi] = v.reshape(H, W)
        return out

    return fwd, adj



# ---------------------------------------------------------------------------
# Command line: Mayo projection DICOMs -> PWLS-Huber volume in HU
# ---------------------------------------------------------------------------

def wfbp_warm_start(sinogram: np.ndarray, geometry: SimpleNamespace, device: str,
                    *, window: str = "shepp-logan", q_param: float = 0.6) -> np.ndarray:
    """Helical WFBP attenuation volume on the image grid, used to start the iterations."""
    from KatNet.baseline.recon_wfbp import ascending_view_order, reconstruct_stierstorfer_wfbp

    ordered_sinogram, ordered_geometry = ascending_view_order(sinogram, geometry)
    volume, _ = reconstruct_stierstorfer_wfbp(
        ordered_sinogram, ordered_geometry, device=device, q_param=q_param, window=window
    )
    return volume


def pwls_huber_recon(args: argparse.Namespace) -> Path:
    """Load the scan, run PWLS-Huber with a selectable projection pair and save the HU volume."""
    from KatNet.baseline.recon_sirt import _postprocess, cli_projector, load_scan, save_reconstruction

    projector = cli_projector(args)
    if args.iterations <= 0:
        raise ValueError("--iterations must be positive")
    if args.gpu_id < 0:
        raise ValueError("--gpu-id must be nonnegative")
    if args.projection_downsample_factor <= 0:
        raise ValueError("--projection-downsample-factor must be positive")
    device = f"cuda:{args.gpu_id}"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sinogram, _, geometry, proj_parser = load_scan(args)
    if projector == "ctorch":
        from KatNet.baseline.ctorch_pair import validate_scan, validate_measurements

        validate_scan(geometry)
        validate_measurements(sinogram, geometry)
    raw_ma = getattr(proj_parser, "tube_current_ma", None)
    tube_current_ma = None
    if raw_ma is not None:
        ma_arr = np.asarray(raw_ma, dtype=np.float32).reshape(-1)
        if ma_arr.shape == (sinogram.shape[0],):
            if getattr(geometry, "ffs_reverse_views", False):
                ma_arr = ma_arr[::-1].copy()
            tube_current_ma = ma_arr
    weights = compute_statistical_weights(
        sinogram,
        tube_current_ma=tube_current_ma,
        mode=args.weighting,
    )
    x0 = None
    if args.warm_start == "wfbp":
        start = time.perf_counter()
        x0 = wfbp_warm_start(sinogram, geometry, device, window=args.wfbp_filter_name)
        logger.info("WFBP warm start in %.1f s", time.perf_counter() - start)
        import torch

        torch.cuda.empty_cache()

    apply_ffs = not bool(getattr(args, "no_ffs", False))
    beta_rel = None if args.beta is not None else args.beta_rel
    volume, info = reconstruct_pwls_huber_diffct(
        sinogram, geometry, proj_parser, weights=weights, device=device,
        iterations=args.iterations, beta=1.0e4 if args.beta is None else args.beta,
        beta_rel=beta_rel, delta_mm_inv=args.delta_mm_inv, padded=not args.image_grid,
        apply_ffs=apply_ffs, x0_target_grid=x0, projector=projector,
    )
    recon = _postprocess(volume, geometry, args)
    reconstruction_path = save_reconstruction(recon, output_dir, args, prefix="pwls_huber")
    summary = {
        "algorithm": f"PWLS-Huber ({projector})",
        "projection_folder": str(args.proj_folder),
        "reconstruction_output": str(reconstruction_path),
        "output_format": "dicom" if args.save_dicom else "tiff",
        "shape": list(recon.shape),
        "hu_calibration": not args.no_hu_calibration,
        "weighting": args.weighting,
        "warm_start": args.warm_start,
        "flying_focal_spot": "applied" if apply_ffs else "disabled",
        **info,
    }
    (output_dir / "pwls_huber_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("PWLS-Huber: %d iterations, relative residual %.4f -> %.4f, %.1f s",
                info["iterations_completed"], info["relative_residual_history"][0],
                info["final_relative_residual"], info["wall_sec"])
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    from KatNet.baseline.recon_sirt import add_scan_arguments, add_projector_argument
    from KatNet.logging_utils import add_logging_arguments

    parser = argparse.ArgumentParser(
        description="Helical PWLS-Huber reconstruction using the calibrated "
                    "KatNet geometry"
    )
    add_scan_arguments(parser, "outputs/pwls_huber_recon")
    add_projector_argument(parser)
    parser.add_argument("--iterations", type=int, default=25, help="Conjugate-gradient iterations (default: 25)")
    parser.add_argument("--beta-rel", type=float, default=1.0e-3,
                        help="Prior strength relative to the median data curvature; 2e-4 keeps more "
                             "resolution, 1e-3 suppresses more noise (default: 1e-3)")
    parser.add_argument("--beta", type=float, default=None,
                        help="Absolute prior strength; overrides --beta-rel when given")
    parser.add_argument("--delta-mm-inv", type=float, default=2.905e-4,
                        help="Huber threshold in 1/mm (default: 2.905e-4, about 15 HU for water at 70 keV)")
    parser.add_argument("--weighting", choices=("transmission", "uniform"), default="transmission",
                        help="Statistical weights: exp(-line integral), mean 1, or uniform (default: transmission)")
    parser.add_argument("--warm-start", choices=("wfbp", "none"), default="wfbp",
                        help="Initial volume (default: wfbp)")
    parser.add_argument("--wfbp-filter-name", default="shepp-logan",
                        choices=("none", "ram-lak", "shepp-logan", "cosine", "hann"),
                        help="Ramp window of the WFBP warm start (default: shepp-logan)")
    add_logging_arguments(parser)
    return parser


def main() -> None:
    from KatNet.logging_utils import configure_logging_from_args

    args = build_parser().parse_args()
    log_path = configure_logging_from_args(args, default_log_file=Path(args.output_dir) / "katnet.log")
    if log_path is not None:
        logger.info("Diagnostic log: %s", log_path)
    pwls_huber_recon(args)


if __name__ == "__main__":
    main()
