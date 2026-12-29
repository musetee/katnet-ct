"""PyTorch nn.Module wrapper and compatibility re-exports for Katsevich backprojection."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from ..core.backprojection import backproject_chunk, katsevich_backproject
from ..core.pi_line import (
    ApproximatePiLineWeights,
    PiLineIndexTheta,
    estimate_lambda_range,
    find_lambda_range_by_approximate_pi_line,
    find_lambda_range_by_pi_line,
    search_sorted_dec_and_inc_sequence,
)
from ..core.plan import as_1d_tensor


class KatsevichBackprojectionGPU(nn.Module):
    """Differentiable Katsevich backprojection layer over a z-slice chunk."""

    def __init__(
        self,
        backproject_lambda_chunk_size: int = 8,
        lambda_range_method: str = "pi_line",
        interp_mode: str = "bilinear",
        accelerated: bool = False,
    ):
        super().__init__()
        self.backproject_lambda_chunk_size = int(backproject_lambda_chunk_size)
        if lambda_range_method not in {"pi_line", "approx_pi_line", "td_window"}:
            raise ValueError(
                "lambda_range_method must be 'pi_line', 'approx_pi_line', or 'td_window'"
            )
        if interp_mode not in {"bilinear", "bicubic"}:
            raise ValueError(f"interp_mode must be 'bilinear' or 'bicubic', got {interp_mode!r}")
        if not isinstance(accelerated, bool):
            raise TypeError("accelerated must be true or false")
        self.lambda_range_method = lambda_range_method
        self.interp_mode = str(interp_mode)
        self.accelerated = accelerated

    def forward(
        self,
        g_filtered: Optional[torch.Tensor],
        gantry_begin_z: float,
        gantry_movements: torch.Tensor,
        total_projs: int,
        source_pos: torch.Tensor,
        lambda_0: float,
        delta_s: float,
        pitch_per_turn_orig: float,
        sod: float,
        sdd: float,
        detector_mode: str,
        detector_psize_u: float,
        detector_psize_w: float,
        detector_cols: int,
        detector_rows: int,
        col_coords: np.ndarray,
        row_coords: np.ndarray,
        x,
        y,
        z_chunk,
        x_vox,
        y_vox,
        Nx,
        Ny,
        dx,
        dy,
        td_mask=None,
        device: Optional[torch.device] = None,
        g_filtered_provider=None,
        accelerated: bool | None = None,
    ) -> torch.Tensor:
        del total_projs, Nx, Ny  # Derived directly from view_angles and x_vox/y_vox shapes.
        default_accelerated = bool(getattr(self, "accelerated", False))
        use_accelerated = default_accelerated if accelerated is None else accelerated
        if not isinstance(use_accelerated, bool):
            raise TypeError("accelerated must be true or false")
        dev = torch.device(device) if device is not None else x_vox.device
        dtype = x_vox.dtype if x_vox.dtype in (torch.float32, torch.float64) else torch.float32
        src_angles = float(lambda_0) + as_1d_tensor(source_pos, device=dev, dtype=torch.float64)
        src_z = float(gantry_begin_z) + as_1d_tensor(gantry_movements, device=dev, dtype=torch.float64)
        return katsevich_backproject(
            g_filtered=g_filtered,
            view_angles=src_angles,
            source_z=src_z,
            z_offset=0.0,
            delta_s=float(delta_s),
            lambda_0=float(lambda_0),
            pitch_per_turn_orig=float(pitch_per_turn_orig),
            sod=float(sod),
            sdd=float(sdd),
            detector_mode=detector_mode,
            detector_psize_u=float(detector_psize_u),
            detector_psize_w=float(detector_psize_w),
            detector_cols=int(detector_cols),
            detector_rows=int(detector_rows),
            col_coords=col_coords,
            row_coords=row_coords,
            x=x,
            y=y,
            z_chunk=z_chunk,
            x_vox=x_vox,
            y_vox=y_vox,
            dx=float(dx),
            dy=float(dy),
            td_mask=td_mask,
            device=dev,
            dtype=dtype,
            lambda_range_method=self.lambda_range_method,
            backproject_lambda_chunk_size=self.backproject_lambda_chunk_size,
            g_filtered_provider=g_filtered_provider,
            interp_mode=self.interp_mode,
            accelerated=use_accelerated,
        )


__all__ = [
    "ApproximatePiLineWeights",
    "KatsevichBackprojectionGPU",
    "PiLineIndexTheta",
    "backproject_chunk",
    "estimate_lambda_range",
    "find_lambda_range_by_approximate_pi_line",
    "find_lambda_range_by_pi_line",
    "search_sorted_dec_and_inc_sequence",
]
