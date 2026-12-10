"""PyTorch nn.Module wrapper for Katsevich CF3-CF6 filtering with adapter hooks."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .._kernel import ensure_kernel_importable
from .frequency_windows import _build_frequency_window  # noqa: F401 (compat re-export)

ensure_kernel_importable()

from katnet_diffct.filtering import cf345_filter
from katnet_diffct.plan import KatsevichPlan, as_1d_tensor


class CF345MergedModule(nn.Module):
    """Merged CF3 forward rebin, CF4 Hilbert filter, CF5 backward rebin, CF6 weight."""

    def __init__(
        self,
        filter_name: str = "ram-lak",
        cf5_col_chunk: int = 128,
        dtype: torch.dtype = torch.float32,
        hilbert_adapter: nn.Module | None = None,
        learnable_hilbert_window: nn.Module | None = None,
        projection_adapter: nn.Module | None = None,
        interp_mode: str = "bilinear",
    ):
        super().__init__()
        self.filter_name = str(filter_name).lower()
        self.cf5_col_chunk = int(cf5_col_chunk)
        self.dtype = dtype
        self.hilbert_adapter = hilbert_adapter
        self.learnable_hilbert_window = learnable_hilbert_window
        self.projection_adapter = projection_adapter
        if interp_mode not in {"bilinear", "bicubic"}:
            raise ValueError(f"interp_mode must be 'bilinear' or 'bicubic', got {interp_mode!r}")
        self.interp_mode = str(interp_mode)
        if hilbert_adapter is not None and learnable_hilbert_window is not None:
            raise ValueError(
                "Use either hilbert_adapter or learnable_hilbert_window, not both"
            )

    def forward(
        self,
        g_filtered: torch.Tensor,
        detector_mode: str,
        detector_rows: int,
        wk_index_map_cf3: torch.Tensor,
        wk_index_map_cf5: torch.Tensor,
        col_coords_cf4: np.ndarray,
        col_coords_cf6: np.ndarray,
        *,
        plan: KatsevichPlan | None = None,
    ) -> torch.Tensor:
        self.detector_rows = int(detector_rows)
        if plan is not None:
            self.delt_u = plan.hilbert_delt_u
        else:
            u_t = as_1d_tensor(col_coords_cf4, dtype=torch.float64)
            self.delt_u = float((u_t[1] - u_t[0]).item()) if u_t.numel() >= 2 else 1.0

        return cf345_filter(
            g_filtered,
            detector_mode=detector_mode,
            wk_index_map_cf3=wk_index_map_cf3,
            wk_index_map_cf5=wk_index_map_cf5,
            col_coords_cf4=col_coords_cf4,
            col_coords_cf6=col_coords_cf6,
            plan=plan,
            filter_name=self.filter_name,
            window=self.learnable_hilbert_window,
            cf5_col_chunk=self.cf5_col_chunk,
            projection_adapter=self.projection_adapter,
            hilbert_adapter=self.hilbert_adapter,
            interp_mode=self.interp_mode,
        )


__all__ = ["CF345MergedModule", "_build_frequency_window"]
