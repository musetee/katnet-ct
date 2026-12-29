"""PI-line integration intervals and lambda-range selection.

Canonical spatial shape for per-voxel PI-line weight tables is ``(H, W, D)``
(i.e. ``(Ny, Nx, Nz)`` matching ``torch.meshgrid(x, y, indexing="xy")``), and
slices returned by ``__getitem__`` have shape ``(B_lambda, H, W, D)``.
"""

from __future__ import annotations

import logging
import math
from typing import Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


class PiLineIndexTheta:
    """Lazy exact PI-line integration weights for backprojection lambda chunks.

    Each view sample ``theta_k`` represents the Voronoi cell
    ``[theta_k - 0.5*step, theta_k + 0.5*step]`` where ``step = |theta[1] - theta[0]|``.
    Its weight is the dimensionless overlap fraction in ``[0, 1]`` with the
    voxel's PI-line interval ``[s_b, s_t]``, guaranteeing:

    - Exact integral conservation: ``sum_k w_k * step == s_t - s_b`` whenever
      ``[s_b, s_t]`` lies within the covered view range.
    - Order independence: ascending (``delta_s > 0``) and descending
      (``delta_s < 0``) view trajectories produce identical weights.
    """

    def __init__(
        self,
        theta_t: torch.Tensor,
        s_b_p: torch.Tensor,
        s_t_p: torch.Tensor,
        *,
        step: float | None = None,
    ):
        if theta_t.ndim != 1 or theta_t.numel() < 2:
            raise ValueError("theta_t must be a 1-D tensor with at least 2 elements")
        if s_b_p.shape != s_t_p.shape or s_b_p.ndim != 3:
            raise ValueError("s_b_p and s_t_p must be 3-D tensors of identical shape (H, W, D)")
        self.theta_t = theta_t
        self.s_b_p = s_b_p
        self.s_t_p = s_t_p
        self.delta_theta = theta_t[1] - theta_t[0]
        if step is None:
            self.step = torch.abs(self.delta_theta)
        else:
            step_f = abs(float(step))
            if not (math.isfinite(step_f) and step_f > 0.0):
                raise ValueError(f"step must be finite and nonzero, got {step!r}")
            self.step = torch.tensor(step_f, device=theta_t.device, dtype=theta_t.dtype)
        if float(self.step.item()) <= 0.0:
            raise ValueError("theta_t must have a nonzero angular step")
        self.theta0 = theta_t[0]

    @property
    def device(self) -> torch.device:
        return self.theta_t.device

    @property
    def dtype(self) -> torch.dtype:
        return self.theta_t.dtype

    @property
    def shape(self) -> Tuple[int, int, int, int]:
        return (int(self.theta_t.numel()), *self.s_b_p.shape)

    def __getitem__(self, item) -> torch.Tensor:
        theta = self.theta_t[item]
        if theta.ndim == 0:
            theta = theta.unsqueeze(0)

        theta_v = theta.view(-1, 1, 1, 1)
        half = 0.5 * self.step
        lo = torch.maximum(theta_v - half, self.s_b_p.unsqueeze(0))
        hi = torch.minimum(theta_v + half, self.s_t_p.unsqueeze(0))
        return torch.clamp((hi - lo) / self.step, min=0.0, max=1.0).to(dtype=self.dtype)


class ApproximatePiLineWeights:
    """Lazy implementation of Noo et al. (2003), equations (59)--(64).

    ``lambda`` may be negative or reversed. Neighbouring residuals are evaluated
    at ``lambda +/- abs(Delta-lambda)`` independently of storage order.
    """

    def __init__(
        self,
        theta: torch.Tensor,
        z_source: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        R0: float,
        D: float,
        pitch_per_turn: float,
        lambda_0: float,
    ):
        self.theta = theta
        self.z_source = z_source
        self.R0 = float(R0)
        self.D = float(D)
        self.pitch_per_turn = float(pitch_per_turn)
        self.lambda_0 = float(lambda_0)
        self.step = float(torch.abs(theta[1] - theta[0]).item())
        if not (math.isfinite(self.step) and self.step > 0.0):
            raise ValueError("theta must have a finite nonzero angular step")

        # Canonical (H, W, D) = (Ny, Nx, Nz) layout matching backproject_chunk.
        self.y, self.x, self.z = torch.meshgrid(y, x, z, indexing="ij")
        dz_dlambda = self.pitch_per_turn / (2.0 * torch.pi)
        self.z_intercept = z_source[0] - dz_dlambda * theta[0]

    @property
    def device(self) -> torch.device:
        return self.theta.device

    @property
    def dtype(self) -> torch.dtype:
        return self.theta.dtype

    @property
    def shape(self) -> Tuple[int, int, int, int]:
        return (int(self.theta.numel()), *self.x.shape)

    def _residuals(self, lam: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        lam_v = lam.view(-1, 1, 1, 1)
        phi = lam_v + self.lambda_0
        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)

        v_star = self.R0 - self.x.unsqueeze(0) * cos_phi - self.y.unsqueeze(0) * sin_phi
        transverse = -self.x.unsqueeze(0) * sin_phi + self.y.unsqueeze(0) * cos_phi
        alpha_star = torch.atan2(transverse, v_star)
        z_source = self.z_intercept + (self.pitch_per_turn / (2.0 * torch.pi)) * lam_v
        w_star = (
            self.D
            * torch.cos(alpha_star)
            / v_star
            * (self.z.unsqueeze(0) - z_source)
        )

        scale = self.D * self.pitch_per_turn / (2.0 * torch.pi * self.R0)
        w_bottom = -scale * (torch.pi / 2.0 + alpha_star) / torch.cos(alpha_star)
        w_top = scale * (torch.pi / 2.0 - alpha_star) / torch.cos(alpha_star)
        return w_top - w_star, w_star - w_bottom

    @staticmethod
    def _safe_fraction(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
        eps = torch.finfo(numerator.dtype).eps
        safe_denominator = torch.where(
            denominator.abs() > eps, denominator, torch.full_like(denominator, eps)
        )
        return numerator / safe_denominator

    def __getitem__(self, item) -> torch.Tensor:
        lam = self.theta[item]
        if lam.ndim == 0:
            lam = lam.unsqueeze(0)

        step = self.step
        r_in, r_out = self._residuals(lam)
        r_in_prev, r_out_prev = self._residuals(lam - step)
        r_in_next, r_out_next = self._residuals(lam + step)
        inside = (r_in >= 0.0) & (r_out >= 0.0)
        weights = inside.to(dtype=self.dtype)
        lam_v = lam.view(-1, 1, 1, 1)

        # First sample inside the PI interval: equations (61) and (64).
        entry_inside = inside & (r_in_prev < 0.0)
        lambda_i = lam_v + self._safe_fraction(r_in * step, r_in_prev - r_in)
        d_in = ((lam_v - lambda_i) / step).clamp(0.0, 1.0)
        weights = torch.where(entry_inside, 0.5 + d_in - 0.5 * d_in.square(), weights)

        # Sample immediately before the interval.
        entry_outside = (~inside) & (r_in < 0.0) & (r_in_next >= 0.0)
        lambda_i_next = (lam_v + step) + self._safe_fraction(
            r_in_next * step, r_in - r_in_next
        )
        d_in_out = ((lam_v - lambda_i_next) / step).clamp(-1.0, 0.0)
        weights = torch.where(
            entry_outside, 0.5 * (1.0 + d_in_out).square(), weights
        )

        # Last sample inside the interval: equations (62) and (64).
        exit_inside = inside & (r_out_next < 0.0)
        lambda_o = lam_v + self._safe_fraction(r_out * step, r_out_prev - r_out)
        d_out = ((lambda_o - lam_v) / step).clamp(0.0, 1.0)
        weights = torch.where(exit_inside, 0.5 + d_out - 0.5 * d_out.square(), weights)

        # Sample immediately after the interval.
        exit_outside = (~inside) & (r_out < 0.0) & (r_out_prev >= 0.0)
        if bool(exit_outside.any()):
            lambda_o_prev = (lam_v - step) + self._safe_fraction(
                r_out_prev * step, self._residuals(lam - 2.0 * step)[1] - r_out_prev
            )
            d_out_out = ((lambda_o_prev - lam_v) / step).clamp(-1.0, 0.0)
            weights = torch.where(
                exit_outside, 0.5 * (1.0 + d_out_out).square(), weights
            )
        return weights.clamp_(0.0, 1.0)


def search_sorted_dec_and_inc_sequence(z_pos_source: torch.Tensor, z_input: torch.Tensor) -> int:
    """Binary search on either an increasing or decreasing 1-D tensor."""
    if z_pos_source[0] < z_pos_source[-1]:
        return int(torch.searchsorted(z_pos_source, z_input, right=False).item())
    z_pos_flip = torch.flip(z_pos_source, dims=[0])
    idx_flip = torch.searchsorted(z_pos_flip, z_input, right=False)
    return int((len(z_pos_source) - idx_flip - 1).item())


def estimate_lambda_range(
    z_chunk: torch.Tensor,
    z_pos_source: torch.Tensor,
    N_lambda: int,
    N_w: int,
    d_w: float,
    Nx: int,
    Ny: int,
    dx: float,
    dy: float,
    R0: float,
    D: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[int, int]:
    """Conservative view index interval for ``td_window`` backprojection."""
    half_w = ((N_w - 1) * 0.5) * d_w
    fov_radius = 0.5 * math.hypot(Nx * dx, Ny * dy)
    z_margin = abs(float((R0 + fov_radius) * half_w / D))
    z_low = float(z_chunk.min().item() - z_margin)
    z_high = float(z_chunk.max().item() + z_margin)

    z_low_idx = search_sorted_dec_and_inc_sequence(
        z_pos_source, torch.tensor(z_low, device=device, dtype=dtype)
    )
    z_high_idx = search_sorted_dec_and_inc_sequence(
        z_pos_source, torch.tensor(z_high, device=device, dtype=dtype)
    )
    start = max(min(z_low_idx, z_high_idx), 0)
    end = min(max(z_low_idx, z_high_idx) + 1, int(N_lambda))
    return start, end


def find_lambda_range_by_approximate_pi_line(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    delta_s: float,
    lambda_0: float,
    theta_all: torch.Tensor,
    z_pos_source: torch.Tensor,
    total_projs: int,
    R0: float,
    D: float,
    pitch_per_turn: float,
) -> Tuple[int, int, ApproximatePiLineWeights]:
    """Build the voxel-dependent trapezoidal weights of Noo equations (59)--(64)."""
    theta = torch.as_tensor(theta_all)
    if theta.numel() < 3:
        raise ValueError("At least three source positions are required")
    measured_step = torch.abs(theta[1:] - theta[:-1])
    if not torch.allclose(
        measured_step,
        torch.full_like(measured_step, abs(float(delta_s))),
        rtol=1e-4,
        atol=1e-6,
    ):
        logger.warning("Noo equations (61)--(64) require uniformly sampled lambda")

    weights = ApproximatePiLineWeights(
        theta=theta,
        z_source=torch.as_tensor(z_pos_source, device=theta.device, dtype=theta.dtype),
        x=torch.as_tensor(x, device=theta.device, dtype=theta.dtype),
        y=torch.as_tensor(y, device=theta.device, dtype=theta.dtype),
        z=torch.as_tensor(z, device=theta.device, dtype=theta.dtype),
        R0=R0,
        D=D,
        pitch_per_turn=pitch_per_turn,
        lambda_0=lambda_0,
    )
    return 0, min(int(total_projs), int(theta.numel())), weights


def find_lambda_range_by_pi_line(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    h: float,
    R: float,
    delta_s: float,
    lambda_0,
    theta_all: torch.Tensor,
    total_projs: int,
    margin: int = 1,
    tol: float = 1e-6,
    maxiter: int = 40,
    *,
    exact_step: bool = False,
) -> Tuple[int, int, PiLineIndexTheta]:
    """Solve exact PI-line endpoints ``[s_b, s_t]`` for every voxel on ``(H, W, D)``.

    When ``exact_step=True``, ``PiLineIndexTheta`` uses ``abs(float(delta_s))``
    as its Voronoi cell width rather than subtracting two quantized adjacent
    entries of ``theta_all``.
    """
    del lambda_0  # View range is derived directly from theta_all[0] and delta_s.
    if not isinstance(exact_step, bool):
        raise TypeError("exact_step must be true or false")
    eps = 1e-8
    R_f, h_f, ds_f = float(R), float(h), float(delta_s)
    if not (math.isfinite(R_f) and R_f > 0.0 and math.isfinite(h_f) and h_f != 0.0):
        raise ValueError(f"R (>0) and h (!=0) must be finite, got R={R_f}, h={h_f}")
    if not (math.isfinite(ds_f) and ds_f != 0.0):
        raise ValueError(f"delta_s must be finite and nonzero, got {ds_f}")

    x_t = torch.as_tensor(x)
    y_t = torch.as_tensor(y, device=x_t.device, dtype=x_t.dtype)
    z_t = torch.as_tensor(z, device=x_t.device, dtype=x_t.dtype)

    # Canonical (H, W, D) = (Ny, Nx, Nz) directly — works for arbitrary H != W.
    y_cor, x_cor, z_cor = torch.meshgrid(y_t / R_f, x_t / R_f, z_t / R_f, indexing="ij")

    rho = torch.sqrt(x_cor * x_cor + y_cor * y_cor)
    if bool((rho >= 1.0 - 1e-6).any()):
        raise ValueError(
            "Reconstruction grid contains voxels at or outside the source radius "
            f"R={R_f:.3f} (max rho/R={float(rho.max().item()):.4f} >= 1)"
        )
    rho_safe = torch.where(rho == 0.0, torch.ones_like(rho), rho)

    gamma = torch.acos(torch.clamp(x_cor / rho_safe, -1.0, 1.0))
    gamma = torch.where(y_cor < 0.0, 2.0 * torch.pi - gamma, gamma)
    gamma = torch.where(rho == 0.0, torch.zeros_like(gamma), gamma)

    beta = torch.remainder(gamma - z_cor / h_f, 2.0 * torch.pi)
    beta = torch.where(beta > torch.pi, beta - 2.0 * torch.pi, beta)

    theta = torch.zeros_like(x_cor)
    one = torch.tensor(1.0, device=theta.device, dtype=theta.dtype)
    for _ in range(int(maxiter)):
        t1 = torch.cos(theta)
        t2 = torch.clamp(one - (rho * rho) * (t1 * t1), min=eps)
        acos_arg = torch.clamp(rho * t1, -1.0 + eps, 1.0 - eps)
        acos_term = torch.acos(acos_arg)
        sqrt_t2 = torch.sqrt(t2)

        g = theta - rho * torch.sin(theta) * acos_term / sqrt_t2
        residual = g - beta
        if float(torch.max(torch.abs(residual)).item()) < float(tol):
            break
        g1 = (one - rho * rho) / (t2 * sqrt_t2) * (sqrt_t2 - rho * t1 * acos_term)
        g1 = torch.where(torch.abs(g1) < eps, torch.full_like(g1, eps), g1)

        theta = torch.clamp(theta - residual / g1, min=-torch.pi, max=torch.pi)

    cos_th = torch.cos(theta)
    alpha_arg = torch.clamp(rho * cos_th, -1.0 + eps, 1.0 - eps)
    alpha = torch.acos(alpha_arg)
    denom = torch.sqrt(torch.clamp(one - (rho * rho) * (cos_th * cos_th), min=eps))
    lambda_t = z_cor / h_f - rho * torch.sin(theta) * alpha / denom
    s_b = (lambda_t - alpha).contiguous()
    s_t = (lambda_t + alpha).contiguous()

    theta_full = torch.as_tensor(theta_all, device=s_b.device, dtype=s_b.dtype).reshape(-1)
    n_views = min(int(total_projs), int(theta_full.numel()))
    if n_views < 2:
        raise ValueError("theta_all must contain at least 2 source views")

    theta_first = float(theta_full[0].item())
    s_b_min = float(torch.min(s_b).item())
    s_t_max = float(torch.max(s_t).item())
    u_b = (s_b_min - theta_first) / ds_f
    u_t = (s_t_max - theta_first) / ds_f
    pad = max(0, int(margin))
    lo_idx = int(math.floor(min(u_b, u_t))) - pad
    hi_idx = int(math.ceil(max(u_b, u_t))) + 1 + pad

    lambda_start_idx = max(0, lo_idx)
    lambda_end_idx = min(n_views, hi_idx)
    theta_t = theta_full[lambda_start_idx:lambda_end_idx]
    if theta_t.numel() < 2:
        raise ValueError(
            f"PI-line view interval [{lambda_start_idx}, {lambda_end_idx}) has fewer than "
            f"2 views (needed angles [{s_b_min:.3f}, {s_t_max:.3f}], scan covers "
            f"[{float(theta_full.min().item()):.3f}, {float(theta_full.max().item()):.3f}])"
        )

    index_theta = PiLineIndexTheta(
        theta_t=theta_t,
        s_b_p=s_b,
        s_t_p=s_t,
        step=abs(ds_f) if exact_step else None,
    )
    return lambda_start_idx, lambda_end_idx, index_theta


__all__ = [
    "ApproximatePiLineWeights",
    "PiLineIndexTheta",
    "estimate_lambda_range",
    "find_lambda_range_by_approximate_pi_line",
    "find_lambda_range_by_pi_line",
    "search_sorted_dec_and_inc_sequence",
]
