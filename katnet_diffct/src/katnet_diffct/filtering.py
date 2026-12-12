"""Katsevich filtering chain: CF1 derivatives, CF3-CF6 filtering, and view cache.

Canonical sinogram layout throughout this module is ``(views, rows, cols)``.
"""

from __future__ import annotations

import inspect
import math
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from .plan import (
    KatsevichPlan,
    _build_cf3_grid,
    as_1d_tensor,
    build_cf5_gather_table,
    build_hilbert_fft,
    build_hilbert_matrix,
)
from .windows import build_frequency_window


def _call_hilbert_adapter(adapter: Callable, g3: torch.Tensor, g4: torch.Tensor) -> torch.Tensor:
    """Dispatch to a 1-arg ``adapter(g4)`` or 2-arg ``adapter(g3, g4)`` without swallowing inner TypeErrors."""
    target = adapter.forward if isinstance(adapter, torch.nn.Module) else adapter
    sig = inspect.signature(target)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs or len(params) >= 2:
        return adapter(g3, g4)
    return adapter(g4)


def cf1_derivative_curve(
    sinogram: torch.Tensor,
    delta_s: float,
    detector_psize_u: float,
    row_coords,
    sdd: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """CF1 combined ``(lambda, alpha)`` derivative for a cylindrical detector.

    ``sinogram`` has shape ``(views, n_w, n_alpha)``; ``row_coords`` are the
    detector heights in millimetres. Output lies on the half-step midpoint grid
    ``(lambda + 0.5*delta_s, row_coords, col_coords + 0.5*detector_psize_u)``.
    """
    if sinogram.ndim != 3:
        raise ValueError(f"sinogram must be 3-D (views, rows, cols), got {tuple(sinogram.shape)}")
    views, n_w, n_alpha = sinogram.shape
    if views < 1:
        raise ValueError("sinogram must contain at least one projection")
    if n_alpha < 2:
        raise ValueError("sinogram must contain at least 2 detector columns")
    ds, du, sdd_f = float(delta_s), float(detector_psize_u), float(sdd)
    if not (math.isfinite(ds) and ds != 0.0 and math.isfinite(du) and du > 0.0 and math.isfinite(sdd_f) and sdd_f > 0.0):
        raise ValueError("delta_s (nonzero), detector_psize_u (>0), and sdd (>0) must be finite")

    dtype, device = sinogram.dtype, sinogram.device
    if views == 1:
        d_deriv = torch.zeros((1, 1, 1, n_w, n_alpha), dtype=dtype, device=device)
    else:
        kernel = torch.tensor(
            [
                [[-0.5 / ds - 0.5 / du, -0.5 / ds + 0.5 / du]],
                [[+0.5 / ds - 0.5 / du, +0.5 / ds + 0.5 / du]],
            ],
            dtype=dtype,
            device=device,
        ).view(1, 1, 2, 1, 2)
        # Discrete 3-D cross-correlation (no kernel flip) on valid interior pairs;
        # replicate-extend the trailing boundary derivative so laterally truncated
        # non-zero projections never suffer a zero-padded -g[..., -1]/du spike.
        d_deriv = F.conv3d(sinogram.unsqueeze(0).unsqueeze(0), kernel)
        d_deriv = F.pad(d_deriv, (0, 1, 0, 0, 0, 1), mode="replicate")

    row_t = as_1d_tensor(row_coords, device=device, dtype=dtype)
    if row_t.numel() != n_w:
        raise ValueError(f"row_coords length ({row_t.numel()}) != sinogram rows ({n_w})")
    sqrt_term = torch.sqrt(torch.clamp(sdd_f * sdd_f + row_t[:, None].pow(2), min=float(eps)))
    return (d_deriv[0, 0] * (sdd_f / sqrt_term)).contiguous()


def cf1_derivative_flat(
    sinogram: torch.Tensor,
    delta_s: float,
    detector_psize_u: float,
    detector_psize_w: float,
    col_coords,
    row_coords,
    sdd: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """CF1 combined derivative on a flat panel (Noo et al. 2003, eq. 40).

    Uses the exact ``2 x 2 x 2`` box-averaged 3-D finite-difference stencils so
    ``d/dlambda``, ``d/dw``, and ``d/du`` all lie on the shared cell midpoint
    ``(lambda + 0.5*delta_s, row_coords + 0.5*dw, col_coords + 0.5*du)`` with
    exact unit derivative gain.
    """
    if sinogram.ndim != 3:
        raise ValueError(f"sinogram must be 3-D (views, rows, cols), got {tuple(sinogram.shape)}")
    views, n_w, n_u = sinogram.shape
    if views < 1:
        raise ValueError("sinogram must contain at least one projection")
    if n_w < 2 or n_u < 2:
        raise ValueError("sinogram must contain at least 2 detector rows and 2 columns")
    ds, du, dw, sdd_f = float(delta_s), float(detector_psize_u), float(detector_psize_w), float(sdd)
    if not (
        math.isfinite(ds) and ds != 0.0
        and math.isfinite(du) and du > 0.0
        and math.isfinite(dw) and dw > 0.0
        and math.isfinite(sdd_f) and sdd_f > 0.0
    ):
        raise ValueError("delta_s (nonzero), detector spacings (>0), and sdd (>0) must be finite")

    dtype, device = sinogram.dtype, sinogram.device
    if views == 1:
        return torch.zeros((1, n_w, n_u), dtype=dtype, device=device)

    # Stacked (3, 1, 2, 2, 2) kernels for [d/dlambda, d/dw, d/du] in one conv3d.
    s_lam = 0.25 / ds
    s_w = 0.25 / dw
    s_u = 0.25 / du
    k_lam = torch.tensor(
        [[[-s_lam, -s_lam], [-s_lam, -s_lam]], [[+s_lam, +s_lam], [+s_lam, +s_lam]]],
        dtype=dtype,
        device=device,
    )
    k_w = torch.tensor(
        [[[-s_w, -s_w], [+s_w, +s_w]], [[-s_w, -s_w], [+s_w, +s_w]]],
        dtype=dtype,
        device=device,
    )
    k_u = torch.tensor(
        [[[-s_u, +s_u], [-s_u, +s_u]], [[-s_u, +s_u], [-s_u, +s_u]]],
        dtype=dtype,
        device=device,
    )
    kernels = torch.stack((k_lam, k_w, k_u), dim=0).unsqueeze(1)  # (3, 1, 2, 2, 2)

    derivs = F.conv3d(sinogram.unsqueeze(0).unsqueeze(0), kernels)  # (1, 3, views-1, n_w-1, n_u-1)
    derivs = F.pad(derivs, (0, 1, 0, 1, 0, 1), mode="replicate")
    d_proj_term = derivs[0, 0]
    d_w_term = derivs[0, 1]
    d_u_term = derivs[0, 2]

    col_t = as_1d_tensor(col_coords, device=device, dtype=dtype)
    row_t = as_1d_tensor(row_coords, device=device, dtype=dtype)
    if col_t.numel() != n_u or row_t.numel() != n_w:
        raise ValueError("col_coords / row_coords lengths must match sinogram detector shape")
    cf1_col = col_t + 0.5 * du
    cf1_row = row_t + 0.5 * dw

    col_sqr = cf1_col[None, :].pow(2)
    row_sqr = cf1_row[:, None].pow(2)
    row_col_prod = cf1_row[:, None] * cf1_col[None, :]
    sqrt_term = torch.sqrt(torch.clamp(sdd_f * sdd_f + row_sqr + col_sqr, min=float(eps)))

    combined = (
        d_proj_term
        + d_u_term * ((col_sqr + sdd_f * sdd_f) / sdd_f)
        + d_w_term * (row_col_prod / sdd_f)
    )
    return (combined * (sdd_f / sqrt_term)).contiguous()


def cf345_filter(
    g_filtered: torch.Tensor,
    detector_mode: str | None = None,
    wk_index_map_cf3: torch.Tensor | None = None,
    wk_index_map_cf5: torch.Tensor | None = None,
    col_coords_cf4=None,
    col_coords_cf6=None,
    *,
    plan: KatsevichPlan | None = None,
    filter_name: str = "ram-lak",
    window: Callable | None = None,
    cf5_col_chunk: int = 128,
    projection_adapter: Callable | None = None,
    hilbert_adapter: Callable | None = None,
    interp_mode: str = "bilinear",
) -> torch.Tensor:
    """Apply CF3 forward rebinning, CF4 Hilbert filtering, CF5 backward rebinning, and CF6 cosine weighting.

    Pass a precomputed :class:`KatsevichPlan` via ``plan=`` to reuse the CF3
    sampling grid, CF4 Hilbert FFT/matrix, CF5 monotonic gather table, and CF6
    cosine weights across batches. Direct tensor arguments remain supported for
    standalone and legacy callers.
    """
    if interp_mode not in {"bilinear", "bicubic"}:
        raise ValueError(f"interp_mode must be 'bilinear' or 'bicubic', got {interp_mode!r}")
    if window is not None and hilbert_adapter is not None:
        raise ValueError("Use either window or hilbert_adapter, not both")
    if g_filtered.ndim != 3:
        raise ValueError(f"g_filtered must be 3-D (views, rows, cols), got {tuple(g_filtered.shape)}")

    device = g_filtered.device
    dtype = g_filtered.dtype
    N, nw, nu = g_filtered.shape

    if plan is not None:
        mode = plan.detector_mode
        if nw != plan.detector_rows or nu != plan.detector_cols:
            raise ValueError(
                f"g_filtered detector shape {(nw, nu)} does not match plan "
                f"{(plan.detector_rows, plan.detector_cols)}"
            )
        cf3_grid = plan.cf3_grid.to(device=device, dtype=dtype)
        cf5_table = plan.cf5_table
        delt_u = plan.hilbert_delt_u
        fht = plan.hilbert_fht.to(device=device)
        cos_col = plan.cos_col.to(device=device, dtype=dtype) if plan.cos_col is not None else None
        cached_h_matrix = plan.hilbert_matrix
    else:
        if detector_mode not in {"curve", "flat"}:
            raise ValueError(f"Unsupported detector_mode: {detector_mode}")
        if wk_index_map_cf3 is None or wk_index_map_cf5 is None or col_coords_cf4 is None:
            raise ValueError("Provide either plan= or explicit wk_index_map_cf3/cf5 and col_coords_cf4")
        mode = detector_mode
        wk_cf3 = wk_index_map_cf3.to(device=device, dtype=dtype)
        wk_cf5 = wk_index_map_cf5.to(device=device, dtype=dtype)
        cf3_grid = _build_cf3_grid(wk_cf3, nw)
        cf5_table = build_cf5_gather_table(wk_cf5, nw)
        u_cor = as_1d_tensor(col_coords_cf4, device=device, dtype=dtype)
        delt_u = float((u_cor[1] - u_cor[0]).item()) if u_cor.numel() >= 2 else 1.0
        fht = build_hilbert_fft(nu, delt_u, mode, dtype=dtype, device=device)
        cos_col = (
            torch.cos(as_1d_tensor(col_coords_cf6, device=device, dtype=dtype)).view(1, 1, -1)
            if mode == "curve"
            else None
        )
        cached_h_matrix = None

    # CF3: forward rebin (u, w) -> (u, psi)
    g3 = F.grid_sample(
        g_filtered.unsqueeze(1),
        cf3_grid.expand(N, -1, -1, -1),
        mode=interp_mode,
        padding_mode="border",
        align_corners=True,
    )[:, 0]
    if projection_adapter is not None:
        g3 = projection_adapter(g3)

    # CF4: Hilbert convolution along detector column u
    if window is not None:
        window_t = window(int(fht.numel()), device=device, dtype=dtype)
        h_matrix = build_hilbert_matrix(fht, window_t, nu)
    elif cached_h_matrix is not None:
        h_matrix = cached_h_matrix.to(device=device, dtype=dtype)
    else:
        window_t = build_frequency_window(filter_name, int(fht.numel()), dtype=dtype, device=device)
        h_matrix = build_hilbert_matrix(fht, window_t, nu)

    x = g3.permute(2, 0, 1).contiguous()  # (nu, N, n_psi)
    g4 = (torch.einsum("ab,bnp->anp", h_matrix, x) * delt_u).permute(1, 2, 0).contiguous()

    if window is None and hilbert_adapter is not None:
        g4 = _call_hilbert_adapter(hilbert_adapter, g3, g4)

    # CF5: backward rebin (u, psi) -> (u, w) via precomputed monotonic gather table
    output = cf5_table.apply(g4, col_chunk=int(cf5_col_chunk), interp_mode=interp_mode)

    # CF6: cosine weighting for cylindrical detectors
    if cos_col is not None:
        output = output * cos_col
    return output


class SlidingFilteredCache:
    """Sliding-window cache ensuring each projection view is filtered at most once.

    Keeps only the active contiguous view interval ``[start, end)`` in memory,
    matching the peak memory of uncached streaming while eliminating redundant
    CF1-CF6 filtering across overlapping ``z`` chunks. Preserves PyTorch
    autograd cleanly across overlapping slices.
    """

    def __init__(self, filter_range_fn: Callable[[int, int], torch.Tensor]):
        self._filter_range = filter_range_fn
        self._start = 0
        self._end = 0
        self._buf: Optional[torch.Tensor] = None
        self.filtered_views_count = 0

    def _compute(self, start: int, end: int) -> torch.Tensor:
        out = self._filter_range(start, end)
        self.filtered_views_count += int(end - start)
        return out

    def __call__(self, start: int, end: int) -> torch.Tensor:
        s, e = int(start), int(end)
        if e <= s:
            raise ValueError(f"Projection interval [{s}, {e}) must be non-empty")
        if self._buf is None or e <= self._start or s >= self._end:
            self._buf = self._compute(s, e)
            self._start, self._end = s, e
            return self._buf

        parts: list[torch.Tensor] = []
        if s < self._start:
            parts.append(self._compute(s, self._start))
        ov_s = max(s, self._start)
        ov_e = min(e, self._end)
        parts.append(self._buf[ov_s - self._start : ov_e - self._start])
        if e > self._end:
            parts.append(self._compute(self._end, e))
        self._buf = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        self._start, self._end = s, e
        return self._buf


__all__ = [
    "SlidingFilteredCache",
    "cf1_derivative_curve",
    "cf1_derivative_flat",
    "cf345_filter",
]
