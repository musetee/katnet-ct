"""Immutable geometry-derived plan, rebinning maps, and precomputed tables.

This module is the single source of truth for Katsevich filtering-line geometry
(Noo, Pack & Heuscher 2003):

- ``psi / tan(psi)`` uses its exact analytic limit ``1 - psi^2/3 - psi^4/45``
  near ``psi = 0`` (avoiding the ``0 / eps = 0`` discontinuity).
- Detector row indices map physical heights ``w_k`` via the actual detector
  ``row_coords`` (``(w_k - row_coords[0]) / detector_psize_w``) rather than
  hardcoding ``0.5 * detector_rows``.
- ``CF5GatherTable`` isolates each column's maximal monotonic branch containing
  ``psi = 0`` (proven to cover the entire Tam-Danielsson window) and precomputes
  all gather indices and linear interpolation weights once per scan.
- ``KatsevichPlan`` validates every geometric invariant at construction time so
  no corrupted plan can silently propagate into reconstruction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch

from .windows import build_frequency_window


def as_1d_tensor(
    values,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Convert a 1-D array-like or tensor to ``(N,)`` on ``device`` without touching NumPy on tensors.

    Safe for CUDA tensors, ``requires_grad=True`` tensors, and negative-stride
    NumPy views.
    """
    if isinstance(values, torch.Tensor):
        t = values.detach()
        target_device = t.device if device is None else torch.device(device)
        return t.to(device=target_device, dtype=dtype).reshape(-1)
    arr = np.ascontiguousarray(np.asarray(values))
    return torch.as_tensor(arr, dtype=dtype, device=device).reshape(-1)


def _to_1d_float64(values, name: str) -> torch.Tensor:
    t = as_1d_tensor(values, device="cpu", dtype=torch.float64)
    if t.numel() == 0 or not torch.isfinite(t).all():
        raise ValueError(f"{name} must be non-empty and finite")
    return t


def _safe_psi_over_tan_psi(psi: torch.Tensor) -> torch.Tensor:
    """Evaluate ``psi / tan(psi)`` with exact continuation at ``psi = 0``."""
    abs_psi = torch.abs(psi)
    if bool((abs_psi >= math.pi - 1e-7).any()):
        raise ValueError("psi_list values must lie strictly within (-pi, pi)")
    small = abs_psi < 1e-4
    psi_sq = psi * psi
    taylor = 1.0 - psi_sq / 3.0 - (psi_sq * psi_sq) / 45.0
    safe_psi = torch.where(small, torch.ones_like(psi), psi)
    return torch.where(small, taylor, safe_psi / torch.tan(safe_psi))


def default_psi_list(
    detector_mode: str,
    detector_rows: int,
    detector_cols: int,
    detector_psize_u: float,
    sdd: float,
    pitch_per_turn: float,
    *,
    psi_samples: int | None = None,
) -> np.ndarray:
    """Nominal TD grid, before geometry-dependent interpolation support is added."""
    if detector_mode == "curve":
        alpha_m = float(detector_psize_u) * int(detector_cols) / 2.0
    elif detector_mode == "flat":
        alpha_m = math.atan((int(detector_cols) * float(detector_psize_u) / 2.0) / float(sdd))
    else:
        raise ValueError(f"Unsupported detector_mode: {detector_mode}")
    if psi_samples is not None:
        n_psi = int(psi_samples)
        if n_psi < 3:
            raise ValueError(f"psi_samples must be >= 3, got {n_psi}")
        M = (n_psi - 1) // 2
    else:
        M = max(1, int(0.5 * int(detector_rows) * (1.0 + (math.pi / 2.0 + alpha_m) * math.tan(alpha_m))))
    sign = 1.0 if float(pitch_per_turn) >= 0.0 else -1.0
    return np.linspace(-math.pi / 2.0 - alpha_m, math.pi / 2.0 + alpha_m, 2 * M + 1) * sign


def build_wk_index_map(
    detector_mode: str,
    col_coords,
    psi_list,
    sdd: float,
    sod: float,
    pitch_per_turn_orig: float,
    detector_psize_w: float,
    detector_rows: int,
    detector_cols: int | None = None,
    *,
    row_coords=None,
    detector_rows_center: float | None = None,
    clamp: bool = False,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Map each ``(psi, column)`` filtering line to a 0-based detector-row index.

    Physical filtering-line height ``w_k`` is converted to 0-based detector-row
    coordinates via ``(w_k - row_coords[0]) / detector_psize_w`` when
    ``row_coords`` is supplied, falling back to ``detector_rows_center - 1``
    (1-based clinical convention) or ``0.5 * (detector_rows - 1)``.
    """
    if detector_mode not in {"flat", "curve"}:
        raise ValueError(f"Unsupported detector_mode: {detector_mode}")
    sdd_f, sod_f = float(sdd), float(sod)
    pitch_f, dw_f = float(pitch_per_turn_orig), float(detector_psize_w)
    rows_i = int(detector_rows)
    if not (math.isfinite(sdd_f) and sdd_f > 0.0):
        raise ValueError(f"sdd must be finite and positive, got {sdd_f}")
    if not (math.isfinite(sod_f) and sod_f > 0.0):
        raise ValueError(f"sod must be finite and positive, got {sod_f}")
    if not (math.isfinite(pitch_f) and pitch_f != 0.0):
        raise ValueError(f"pitch_per_turn must be finite and nonzero, got {pitch_f}")
    if not (math.isfinite(dw_f) and dw_f > 0.0):
        raise ValueError(f"detector_psize_w must be finite and positive, got {dw_f}")
    if rows_i < 2:
        raise ValueError(f"detector_rows must be >= 2, got {rows_i}")

    u_t = _to_1d_float64(col_coords, "col_coords")
    if detector_cols is not None and u_t.numel() != int(detector_cols):
        raise ValueError(
            f"col_coords length ({u_t.numel()}) does not match detector_cols ({int(detector_cols)})"
        )
    psi_t = _to_1d_float64(psi_list, "psi_list")
    term_t = _safe_psi_over_tan_psi(psi_t)

    u_row = u_t.view(1, -1)
    psi_col = psi_t.view(-1, 1)
    term_col = term_t.view(-1, 1)

    scale = (sdd_f * pitch_f) / (2.0 * math.pi * sod_f)
    if detector_mode == "flat":
        w_k = scale * (psi_col + term_col * (u_row / sdd_f))
    else:
        w_k = scale * (psi_col * torch.cos(u_row) + term_col * torch.sin(u_row))

    if row_coords is not None:
        row_t = _to_1d_float64(row_coords, "row_coords")
        if row_t.numel() != rows_i:
            raise ValueError(
                f"row_coords length ({row_t.numel()}) does not match detector_rows ({rows_i})"
            )
        w_k_index = (w_k - float(row_t[0].item())) / dw_f
    elif detector_rows_center is not None:
        # Clinical 1-based row centre: row_coords[i] = (i + 1 - center) * dw,
        # so w = 0 sits at 0-based index (center - 1).
        w_k_index = w_k / dw_f + (float(detector_rows_center) - 1.0)
    else:
        w_k_index = w_k / dw_f + 0.5 * (rows_i - 1)

    if clamp:
        w_k_index = torch.clamp(w_k_index, min=0.0, max=float(rows_i - 1))

    target_device = torch.device(device) if device is not None else torch.device("cpu")
    return w_k_index.to(device=target_device, dtype=dtype)


def _td_bounds(
    detector_mode: str, col_t: torch.Tensor, sdd_f: float, sod_f: float, pitch_f: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lower and upper Tam-Danielsson heights in detector millimetres."""
    if detector_mode == "flat":
        factor = pitch_f / (2.0 * math.pi * sod_f * sdd_f) * (col_t * col_t + sdd_f * sdd_f)
        proj_row_a = -factor * (0.5 * math.pi + torch.atan(col_t / sdd_f))
        proj_row_b = factor * (0.5 * math.pi - torch.atan(col_t / sdd_f))
    else:
        factor = pitch_f * sdd_f / (2.0 * math.pi * sod_f) / torch.cos(col_t)
        proj_row_a = -factor * (0.5 * math.pi + col_t)
        proj_row_b = factor * (0.5 * math.pi - col_t)

    w_bottom = torch.minimum(proj_row_a, proj_row_b).view(1, -1)
    w_top = torch.maximum(proj_row_a, proj_row_b).view(1, -1)
    return w_bottom, w_top


def _bracket_td_rows(
    psi: torch.Tensor,
    mode: str,
    cols: torch.Tensor,
    rows: torch.Tensor,
    cf1_cols: torch.Tensor,
    cf1_rows: torch.Tensor,
    sdd: float,
    sod: float,
    pitch: float,
    dw: float,
) -> torch.Tensor:
    """Extend the automatic grid just enough for axial interpolation at PI endpoints.

    A ray inside the TD window can sample a detector row just outside it.
    CF5 zeros rows not spanned by the filtering curves. Keep the existing
    samples and add whole curves only where CF3 can read measured data.
    """
    step = psi[-1] - psi[-2]
    # The automatic grid is symmetric, with |psi_max| >= pi/2. Stop before
    # the pole at pi and preserve the original order for negative pitch.
    edge = psi[-1] + step * torch.arange(psi.numel() // 2, dtype=psi.dtype, device=psi.device)
    edge = edge[edge.abs() < math.pi - 1e-7]
    if edge.numel() < 2:
        return psi
    candidates = torch.cat((-edge, edge))

    def indices(u: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return build_wk_index_map(
            mode, u, candidates, sdd, sod, pitch, dw, rows.numel(), cols.numel(),
            row_coords=w, dtype=torch.float64,
        ).view(2, -1, cols.numel())

    # Each filtering line uses all detector columns. Neither end may rely
    # on border padding, even when CF1 samples a shifted flat-panel grid.
    source = indices(cf1_cols, cf1_rows)
    # Flat-panel CF1 uses adjacent rows and replicates its last derivative.
    last = rows.numel() - (2 if mode == "flat" else 1)
    inside = ((source >= 0) & (source <= last)).all(dim=2).all(dim=0)
    available = inside.cumprod(0).bool()[:, None]
    lower, upper = _td_bounds(mode, cols, sdd, sod, pitch)
    below = torch.floor((lower - rows[0]) / dw)
    above = torch.ceil((upper - rows[0]) / dw)
    low, high = indices(cols, rows)

    # First crossing per column. A missing crossing returns zero, so an
    # unreachable neighbour cannot force extension past the physical data.
    def required(reached: torch.Tensor) -> int:
        return int((reached & available).int().argmax(dim=0).max())

    count = max(required(low <= below), required(high >= above))
    if count == 0:
        return psi
    extra = edge[1 : count + 1]
    return torch.cat((-extra.flip(0), psi, extra))


def build_td_mask(
    detector_mode: str,
    col_coords,
    row_coords,
    td_smoothing: float,
    sdd: float,
    sod: float,
    pitch_per_turn_orig: float,
    detector_psize_w: float,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Tam-Danielsson window mask on ``(rows, cols)``, tapered by ``td_smoothing`` rows."""
    if detector_mode not in {"flat", "curve"}:
        raise ValueError(f"Unsupported detector_mode: {detector_mode}")
    a = float(td_smoothing)
    dw = float(detector_psize_w)
    sdd_f, sod_f, pitch_f = float(sdd), float(sod), float(pitch_per_turn_orig)
    if a < 0.0 or not math.isfinite(a):
        raise ValueError(f"td_smoothing must be finite and >= 0, got {a}")
    if dw <= 0.0 or not math.isfinite(dw):
        raise ValueError(f"detector_psize_w must be finite and > 0, got {dw}")

    col_t = _to_1d_float64(col_coords, "col_coords")
    row_t = _to_1d_float64(row_coords, "row_coords")

    w_bottom, w_top = _td_bounds(detector_mode, col_t, sdd_f, sod_f, pitch_f)
    W = row_t.view(-1, 1).expand(row_t.numel(), col_t.numel())

    if a == 0.0:
        mask = ((W >= w_bottom) & (W <= w_top)).to(torch.float64)
    else:
        taper = a * dw
        w_top_high = w_top + taper
        w_top_low = w_top - taper
        w_bottom_high = w_bottom + taper
        w_bottom_low = w_bottom - taper
        mask = torch.zeros_like(W)
        mask[(W >= w_bottom_high) & (W <= w_top_low)] = 1.0
        idx_upper = (W > w_top_low) & (W < w_top_high)
        mask[idx_upper] = ((w_top_high - W) / (2.0 * taper))[idx_upper]
        idx_lower = (W > w_bottom_low) & (W < w_bottom_high)
        mask[idx_lower] = ((W - w_bottom_low) / (2.0 * taper))[idx_lower]

    target_device = torch.device(device) if device is not None else torch.device("cpu")
    return mask.to(device=target_device, dtype=dtype)


@dataclass(frozen=True)
class CF5GatherTable:
    """Precomputed monotonic CF5 backward-rebinning lookup table.

    Shapes are ``(n_cols, n_rows)``. Every gather index lies inside the maximal
    non-decreasing ``psi`` branch containing ``psi = 0`` for its column, so
    high-fan-angle fold-back beyond the Tam-Danielsson window can never corrupt
    the ``searchsorted`` lookup.
    """

    idx_lower: torch.Tensor
    idx_upper: torch.Tensor
    weight: torch.Tensor
    valid_mask: torch.Tensor
    n_psi: int
    n_cols: int
    n_rows: int
    branch_lo: Optional[torch.Tensor] = None
    branch_hi: Optional[torch.Tensor] = None

    def to(self, *, device: torch.device | None = None, dtype: torch.dtype | None = None) -> "CF5GatherTable":
        return CF5GatherTable(
            idx_lower=self.idx_lower.to(device=device),
            idx_upper=self.idx_upper.to(device=device),
            weight=self.weight.to(device=device, dtype=dtype),
            valid_mask=self.valid_mask.to(device=device),
            n_psi=self.n_psi,
            n_cols=self.n_cols,
            n_rows=self.n_rows,
            branch_lo=None if self.branch_lo is None else self.branch_lo.to(device=device),
            branch_hi=None if self.branch_hi is None else self.branch_hi.to(device=device),
        )

    def apply(
        self,
        g4: torch.Tensor,
        *,
        col_chunk: int = 128,
        interp_mode: str = "bilinear",
    ) -> torch.Tensor:
        """Backward-rebin ``g4`` from ``(N, n_psi, n_cols)`` to ``(N, n_rows, n_cols)``."""
        if interp_mode not in {"bilinear", "bicubic"}:
            raise ValueError(f"interp_mode must be 'bilinear' or 'bicubic', got {interp_mode!r}")
        n_proj, n_psi, n_cols = g4.shape
        if n_psi != self.n_psi or n_cols != self.n_cols:
            raise ValueError(
                f"g4 shape {(n_proj, n_psi, n_cols)} does not match CF5GatherTable "
                f"(n_psi={self.n_psi}, n_cols={self.n_cols})"
            )
        device, dtype = g4.device, g4.dtype
        idx_lower_all = self.idx_lower.to(device=device)
        idx_upper_all = self.idx_upper.to(device=device)
        weight_all = self.weight.to(device=device, dtype=dtype)
        valid_all = self.valid_mask.to(device=device, dtype=dtype)
        use_cubic = interp_mode == "bicubic"
        lo_all = None if self.branch_lo is None else self.branch_lo.to(device=device)
        hi_all = None if self.branch_hi is None else self.branch_hi.to(device=device)

        input_col_major = g4.permute(0, 2, 1).contiguous()  # (N, n_cols, n_psi)
        chunk = max(1, int(col_chunk))
        pieces = []
        for col_start in range(0, n_cols, chunk):
            col_end = min(col_start + chunk, n_cols)
            inp = input_col_major[:, col_start:col_end, :]
            il_2d = idx_lower_all[col_start:col_end]
            iu_2d = idx_upper_all[col_start:col_end]
            il = il_2d.unsqueeze(0).expand(n_proj, -1, -1)
            iu = iu_2d.unsqueeze(0).expand(n_proj, -1, -1)
            w = weight_all[col_start:col_end].unsqueeze(0)
            v = valid_all[col_start:col_end].unsqueeze(0)
            f0 = torch.gather(inp, 2, il)
            f1 = torch.gather(inp, 2, iu)
            if use_cubic:
                if lo_all is not None and hi_all is not None:
                    lo_c = lo_all[col_start:col_end, None]
                    hi_c = hi_all[col_start:col_end, None]
                    im1_2d = torch.maximum(il_2d - 1, lo_c)
                    ip2_2d = torch.minimum(iu_2d + 1, hi_c)
                else:
                    im1_2d = torch.clamp(il_2d - 1, min=0, max=n_psi - 1)
                    ip2_2d = torch.clamp(iu_2d + 1, min=0, max=n_psi - 1)
                fm1 = torch.gather(inp, 2, im1_2d.unsqueeze(0).expand(n_proj, -1, -1))
                fp2 = torch.gather(inp, 2, ip2_2d.unsqueeze(0).expand(n_proj, -1, -1))
                w2 = w * w
                w3 = w2 * w
                interp = 0.5 * (
                    (2.0 * f0)
                    + (-fm1 + f1) * w
                    + (2.0 * fm1 - 5.0 * f0 + 4.0 * f1 - fp2) * w2
                    + (-fm1 + 3.0 * f0 - 3.0 * f1 + fp2) * w3
                )
                pieces.append(interp * v)
            else:
                pieces.append(((1.0 - w) * f0 + w * f1) * v)
        out_col_major = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)
        return out_col_major.permute(0, 2, 1).contiguous()


def build_cf5_gather_table(
    wk_index_map_cf5: torch.Tensor,
    detector_rows: int,
    *,
    center_psi_index: int | None = None,
) -> CF5GatherTable:
    """Precompute ``CF5GatherTable`` on each column's monotonic TD branch."""
    if wk_index_map_cf5.ndim != 2:
        raise ValueError(f"wk_index_map_cf5 must be 2-D (n_psi, n_cols), got {tuple(wk_index_map_cf5.shape)}")
    if not torch.isfinite(wk_index_map_cf5).all():
        raise ValueError("wk_index_map_cf5 contains NaN or Inf")
    n_psi, n_cols = int(wk_index_map_cf5.shape[0]), int(wk_index_map_cf5.shape[1])
    n_rows = int(detector_rows)
    if n_psi < 2 or n_rows < 2 or n_cols < 1:
        raise ValueError(f"Invalid CF5 dimensions: n_psi={n_psi}, n_rows={n_rows}, n_cols={n_cols}")

    device = wk_index_map_cf5.device
    dtype = wk_index_map_cf5.dtype
    wk = wk_index_map_cf5.permute(1, 0).contiguous().to(torch.float64)  # (n_cols, n_psi)

    m0 = n_psi // 2 if center_psi_index is None else int(center_psi_index)
    if not (0 <= m0 < n_psi):
        raise ValueError(f"center_psi_index {m0} out of range [0, {n_psi})")

    # Extract each column's maximal non-decreasing branch containing m0.
    diffs = wk[:, 1:] - wk[:, :-1]  # (n_cols, n_psi - 1)
    if m0 < n_psi - 1:
        bad_up = (diffs[:, m0:] < 0.0).cumsum(dim=1) > 0
        hi_idx = (n_psi - 1) - bad_up.sum(dim=1)
    else:
        bad_up = torch.zeros((n_cols, 0), dtype=torch.bool, device=device)
        hi_idx = torch.full((n_cols,), n_psi - 1, dtype=torch.long, device=device)

    if m0 > 0:
        bad_dn = (diffs[:, :m0] < 0.0).flip(dims=[1]).cumsum(dim=1).flip(dims=[1]) > 0
        lo_idx = bad_dn.sum(dim=1)
    else:
        bad_dn = torch.zeros((n_cols, 0), dtype=torch.bool, device=device)
        lo_idx = torch.zeros((n_cols,), dtype=torch.long, device=device)

    wk_search = wk.clone()
    if m0 > 0:
        wk_search[:, :m0] = torch.where(
            bad_dn, torch.full_like(wk[:, :m0], float("-inf")), wk[:, :m0]
        )
    if m0 < n_psi - 1:
        wk_search[:, m0 + 1 :] = torch.where(
            bad_up, torch.full_like(wk[:, m0 + 1 :], float("inf")), wk[:, m0 + 1 :]
        )

    min_wk = wk.gather(1, lo_idx[:, None])
    max_wk = wk.gather(1, hi_idx[:, None])
    w_query = torch.arange(n_rows, dtype=torch.float64, device=device).unsqueeze(0).expand(n_cols, -1).contiguous()
    valid_mask = (w_query >= min_wk) & (w_query <= max_wk)

    idx_upper = torch.searchsorted(wk_search.contiguous(), w_query, right=True)
    lo_b = lo_idx[:, None]
    hi_b = hi_idx[:, None]
    idx_lower = torch.minimum(torch.maximum(idx_upper - 1, lo_b), hi_b)
    idx_upper = torch.minimum(torch.maximum(idx_upper, lo_b), hi_b)

    wk0 = torch.gather(wk, 1, idx_lower)
    wk1 = torch.gather(wk, 1, idx_upper)
    denom = wk1 - wk0
    nonzero = torch.abs(denom) >= 1e-9
    safe_denom = torch.where(nonzero, denom, torch.ones_like(denom))
    weight = torch.where(nonzero, (w_query - wk0) / safe_denom, torch.zeros_like(denom))
    weight = torch.clamp(weight, min=0.0, max=1.0)

    return CF5GatherTable(
        idx_lower=idx_lower.contiguous(),
        idx_upper=idx_upper.contiguous(),
        weight=weight.to(dtype=dtype).contiguous(),
        valid_mask=valid_mask.contiguous(),
        n_psi=n_psi,
        n_cols=n_cols,
        n_rows=n_rows,
        branch_lo=lo_idx.contiguous(),
        branch_hi=hi_idx.contiguous(),
    )


def build_hilbert_fft(
    n_cols: int,
    delt_u: float,
    detector_mode: str,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Base unwindowed CF4 Hilbert kernel FFT of length ``2 * n_cols - 1``."""
    L = int(n_cols)
    if L < 2:
        raise ValueError(f"n_cols must be >= 2, got {L}")
    du = float(delt_u)
    if not (math.isfinite(du) and du > 0.0):
        raise ValueError(f"delt_u must be finite and positive, got {du}")
    uu = (torch.arange(-L + 1, L, dtype=dtype, device=device) * du) - 0.5 * du
    if detector_mode == "curve":
        sin_u = torch.sin(uu)
        h_t = (1.0 - torch.cos(math.pi / du * sin_u)) / (math.pi * sin_u)
        h_t = torch.where(sin_u == 0, torch.zeros_like(h_t), h_t)
    elif detector_mode == "flat":
        h_t = 1.0 / (math.pi * uu)
        h_t = torch.where(uu == 0, torch.zeros_like(h_t), h_t)
    else:
        raise ValueError(f"Unsupported detector_mode: {detector_mode}")
    return torch.fft.fft(h_t)


def build_hilbert_matrix(
    fht: torch.Tensor,
    window_t: torch.Tensor,
    n_cols: int,
) -> torch.Tensor:
    """Build the ``(L, L)`` Toeplitz Hilbert convolution matrix from ``fht * window_t``."""
    L = int(n_cols)
    h_t = torch.real(torch.fft.ifft(fht * window_t))
    h_t = torch.where(torch.isnan(h_t), torch.zeros_like(h_t), h_t)
    row = torch.arange(L, device=h_t.device)[:, None]
    col = torch.arange(L, device=h_t.device)[None, :]
    return h_t[row + (L - 1 - col)]


def _build_cf3_grid(wk_index_map_cf3: torch.Tensor, n_rows: int) -> torch.Tensor:
    n_psi, n_cols = int(wk_index_map_cf3.shape[0]), int(wk_index_map_cf3.shape[1])
    u_idx = torch.arange(n_cols, device=wk_index_map_cf3.device, dtype=wk_index_map_cf3.dtype)
    x_norm = (2.0 * u_idx / (n_cols - 1) - 1.0).view(1, n_cols).expand(n_psi, -1)
    y_norm = 2.0 * wk_index_map_cf3 / (n_rows - 1) - 1.0
    return torch.stack((x_norm, y_norm), dim=-1).unsqueeze(0).contiguous()


@dataclass(frozen=True)
class KatsevichPlan:
    """Immutable precomputed plan for one helical detector geometry.

    Constructed once per scan via :meth:`from_geometry`. All geometric
    invariants (finite parameters, strictly increasing detector axes, monotonic
    Tam-Danielsson rebinning branch) are verified before any reconstruction
    work starts.
    """

    detector_mode: str
    detector_rows: int
    detector_cols: int
    detector_psize_u: float
    detector_psize_w: float
    sod: float
    sdd: float
    pitch_per_turn: float
    col_coords: torch.Tensor
    row_coords: torch.Tensor
    cf1_col_coords: torch.Tensor
    cf1_row_coords: torch.Tensor
    psi_list: torch.Tensor
    wk_index_map_cf3: torch.Tensor
    wk_index_map_cf5: torch.Tensor
    cf3_grid: torch.Tensor
    cf5_table: CF5GatherTable
    hilbert_fht: torch.Tensor
    hilbert_delt_u: float
    hilbert_matrix: Optional[torch.Tensor]
    cos_col: Optional[torch.Tensor]
    td_mask: Optional[torch.Tensor]

    @classmethod
    def from_geometry(
        cls,
        *,
        detector_mode: str,
        col_coords,
        row_coords,
        detector_psize_u: float,
        detector_psize_w: float,
        sod: float,
        sdd: float,
        pitch_per_turn: float,
        psi_list=None,
        psi_samples: int | None = None,
        cf1_col_coords=None,
        cf1_row_coords=None,
        window: str | Callable = "ram-lak",
        td_smoothing: float = 0.6,
        build_td: bool = False,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "KatsevichPlan":
        if detector_mode not in {"curve", "flat"}:
            raise ValueError(f"Unsupported detector_mode: {detector_mode}")
        dev = torch.device(device)
        du = float(detector_psize_u)
        dw = float(detector_psize_w)
        sod_f, sdd_f, pitch_f = float(sod), float(sdd), float(pitch_per_turn)
        if not (math.isfinite(du) and du > 0.0 and math.isfinite(dw) and dw > 0.0):
            raise ValueError("detector_psize_u and detector_psize_w must be finite and positive")
        if not (math.isfinite(sod_f) and sod_f > 0.0 and math.isfinite(sdd_f) and sdd_f > 0.0):
            raise ValueError("sod and sdd must be finite and positive")
        if not (math.isfinite(pitch_f) and pitch_f != 0.0):
            raise ValueError("pitch_per_turn must be finite and nonzero")

        col_64 = _to_1d_float64(col_coords, "col_coords")
        row_64 = _to_1d_float64(row_coords, "row_coords")
        n_cols, n_rows = int(col_64.numel()), int(row_64.numel())
        if n_cols < 2 or n_rows < 2:
            raise ValueError(f"Detector must be at least 2x2, got ({n_rows}, {n_cols})")
        if bool((col_64[1:] <= col_64[:-1]).any()):
            raise ValueError("col_coords must be strictly increasing")
        if bool((row_64[1:] <= row_64[:-1]).any()):
            raise ValueError("row_coords must be strictly increasing")

        cf1_col_64 = (
            col_64 + 0.5 * du
            if cf1_col_coords is None
            else _to_1d_float64(cf1_col_coords, "cf1_col_coords")
        )
        if cf1_row_coords is not None:
            cf1_row_64 = _to_1d_float64(cf1_row_coords, "cf1_row_coords")
        elif detector_mode == "flat":
            # Noo et al. (2003) eq. (40): flat CF1 differentiates on the 2x2x2
            # cell midpoint, shifting both columns and rows by half a pitch.
            cf1_row_64 = row_64 + 0.5 * dw
        else:
            cf1_row_64 = row_64

        if psi_list is None:
            psi_64 = torch.as_tensor(
                default_psi_list(
                    detector_mode, n_rows, n_cols, du, sdd_f, pitch_f, psi_samples=psi_samples
                ),
                dtype=torch.float64,
            )
            # Explicit grids and sample counts keep their requested support.
            if psi_samples is None:
                psi_64 = _bracket_td_rows(
                    psi_64, detector_mode, col_64, row_64, cf1_col_64, cf1_row_64,
                    sdd_f, sod_f, pitch_f, dw,
                )
        else:
            psi_64 = _to_1d_float64(psi_list, "psi_list")
            if psi_64.numel() < 2:
                raise ValueError("psi_list must contain at least 2 filtering lines")

        # Verify ordering: pitch * psi must increase along the psi axis so CF5
        # maps increasing psi index to increasing detector height inside the TD window.
        signed_psi = psi_64 * (1.0 if pitch_f > 0.0 else -1.0)
        if bool((signed_psi[1:] <= signed_psi[:-1]).any()):
            raise ValueError(
                "psi_list must be strictly monotonic in the sign of pitch_per_turn"
            )

        center_idx = int(torch.argmin(torch.abs(psi_64)).item())

        wk_cf3 = build_wk_index_map(
            detector_mode,
            cf1_col_64,
            psi_64,
            sdd_f,
            sod_f,
            pitch_f,
            dw,
            n_rows,
            n_cols,
            row_coords=cf1_row_64,
            clamp=False,
            dtype=dtype,
            device=dev,
        )
        wk_cf5 = build_wk_index_map(
            detector_mode,
            col_64,
            psi_64,
            sdd_f,
            sod_f,
            pitch_f,
            dw,
            n_rows,
            n_cols,
            row_coords=row_64,
            clamp=False,
            dtype=dtype,
            device=dev,
        )

        # Invariant check: inside the Tam-Danielsson psi interval
        # [-pi/2 - alpha, +pi/2 - alpha] (identical for both pitch signs, since
        # psi_list flips sign with pitch), wk_cf5 must be strictly increasing in
        # psi index for every column.
        alpha_64 = col_64 if detector_mode == "curve" else torch.atan(col_64 / sdd_f)
        in_td = (psi_64[:, None] >= -0.5 * math.pi - alpha_64[None, :] - 1e-7) & (
            psi_64[:, None] <= 0.5 * math.pi - alpha_64[None, :] + 1e-7
        )
        td_pairs = in_td[:-1] & in_td[1:]
        if bool(td_pairs.any()):
            wk_cf5_cpu = wk_cf5.detach().to(device="cpu", dtype=torch.float64)
            td_diffs = (wk_cf5_cpu[1:] - wk_cf5_cpu[:-1])[td_pairs]
            if bool((td_diffs <= 0.0).any()):
                raise ValueError(
                    "KatsevichPlan invariant violated: wk_index_map_cf5 is not strictly "
                    "increasing inside the Tam-Danielsson window"
                )

        cf3_grid = _build_cf3_grid(wk_cf3, n_rows)
        cf5_table = build_cf5_gather_table(wk_cf5, n_rows, center_psi_index=center_idx)

        hilbert_delt_u = float((cf1_col_64[1] - cf1_col_64[0]).item())
        hilbert_fht = build_hilbert_fft(
            n_cols, hilbert_delt_u, detector_mode, dtype=dtype, device=dev
        )
        if callable(window):
            hilbert_matrix = None
        else:
            window_t = build_frequency_window(
                str(window), int(hilbert_fht.numel()), dtype=dtype, device=dev
            )
            hilbert_matrix = build_hilbert_matrix(hilbert_fht, window_t, n_cols)

        col_t = col_64.to(device=dev, dtype=dtype)
        row_t = row_64.to(device=dev, dtype=dtype)
        cf1_col_t = cf1_col_64.to(device=dev, dtype=dtype)
        cf1_row_t = cf1_row_64.to(device=dev, dtype=dtype)
        psi_t = psi_64.to(device=dev, dtype=dtype)
        cos_col = torch.cos(col_t).view(1, 1, -1) if detector_mode == "curve" else None
        td_mask = (
            build_td_mask(
                detector_mode,
                col_64,
                row_64,
                td_smoothing,
                sdd_f,
                sod_f,
                pitch_f,
                dw,
                dtype=dtype,
                device=dev,
            )
            if build_td
            else None
        )

        return cls(
            detector_mode=detector_mode,
            detector_rows=n_rows,
            detector_cols=n_cols,
            detector_psize_u=du,
            detector_psize_w=dw,
            sod=sod_f,
            sdd=sdd_f,
            pitch_per_turn=pitch_f,
            col_coords=col_t,
            row_coords=row_t,
            cf1_col_coords=cf1_col_t,
            cf1_row_coords=cf1_row_t,
            psi_list=psi_t,
            wk_index_map_cf3=wk_cf3,
            wk_index_map_cf5=wk_cf5,
            cf3_grid=cf3_grid,
            cf5_table=cf5_table,
            hilbert_fht=hilbert_fht,
            hilbert_delt_u=hilbert_delt_u,
            hilbert_matrix=hilbert_matrix,
            cos_col=cos_col,
            td_mask=td_mask,
        )


# Legacy private aliases.
_build_wk_index_map = build_wk_index_map
_build_td_mask = build_td_mask

__all__ = [
    "CF5GatherTable",
    "KatsevichPlan",
    "as_1d_tensor",
    "build_cf5_gather_table",
    "build_hilbert_fft",
    "build_hilbert_matrix",
    "build_td_mask",
    "build_wk_index_map",
    "default_psi_list",
    "_build_td_mask",
    "_build_wk_index_map",
]
