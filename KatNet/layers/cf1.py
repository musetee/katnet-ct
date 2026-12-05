"""PyTorch nn.Module wrappers for Katsevich CF1 derivative kernels."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from .._kernel import ensure_kernel_importable

ensure_kernel_importable()

from katnet_diffct.filtering import cf1_derivative_curve, cf1_derivative_flat


def _prepare_sinogram(
    sinogram: torch.Tensor, compute_device: Optional[str | torch.device]
) -> torch.Tensor:
    device = torch.device(compute_device) if compute_device is not None else sinogram.device
    dtype = sinogram.dtype if sinogram.dtype in (torch.float32, torch.float64) else torch.float32
    return sinogram.to(device=device, dtype=dtype)


class DifferentiableCF1Curve(nn.Module):
    """Differentiable CF1 derivative layer for cylindrical detectors."""

    def __init__(self, eps: float = 1e-8, pad_lambda: int = 1):
        super().__init__()
        self.eps = float(eps)
        self.pad_lambda = int(pad_lambda)

    def forward(
        self,
        sinogram: torch.Tensor,
        delta_s: float,
        detector_psize_u: float,
        row_coords: np.ndarray,
        sdd: float,
        compute_device: Optional[str | torch.device] = None,
        cf1_output_on_cpu: bool = False,
    ) -> torch.Tensor:
        out = cf1_derivative_curve(
            _prepare_sinogram(sinogram, compute_device),
            delta_s=delta_s,
            detector_psize_u=detector_psize_u,
            row_coords=row_coords,
            sdd=sdd,
            eps=self.eps,
        )
        return out.cpu() if cf1_output_on_cpu else out


class DifferentiableCF1Flat(nn.Module):
    """Differentiable CF1 derivative layer for flat-panel detectors (Noo eq. 40)."""

    def __init__(
        self,
        detector_cols: int,
        detector_rows: int,
        sdd: float,
        delta_s: float,
        detector_psize_u: float,
        detector_psize_w: float,
        col_coords: np.ndarray,
        row_coords: np.ndarray,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.eps = float(eps)
        self.detector_cols = int(detector_cols)
        self.detector_rows = int(detector_rows)
        self.sdd = float(sdd)
        self.delta_s = float(delta_s)
        self.detector_psize_u = float(detector_psize_u)
        self.detector_psize_w = float(detector_psize_w)
        self.col_coords = (
            col_coords.detach().cpu().numpy().astype(np.float32)
            if isinstance(col_coords, torch.Tensor)
            else np.asarray(col_coords, dtype=np.float32)
        )
        self.row_coords = (
            row_coords.detach().cpu().numpy().astype(np.float32)
            if isinstance(row_coords, torch.Tensor)
            else np.asarray(row_coords, dtype=np.float32)
        )
        self.cf1_col_coords = self.col_coords + 0.5 * self.detector_psize_u
        self.cf1_row_coords = self.row_coords + 0.5 * self.detector_psize_w

    def forward(
        self,
        sinogram: torch.Tensor,
        compute_device: Optional[str | torch.device] = None,
        cf1_output_on_cpu: bool = False,
        gantry_begin_z: float = 0.0,
    ) -> torch.Tensor:
        del gantry_begin_z
        out = cf1_derivative_flat(
            _prepare_sinogram(sinogram, compute_device),
            delta_s=self.delta_s,
            detector_psize_u=self.detector_psize_u,
            detector_psize_w=self.detector_psize_w,
            col_coords=self.col_coords,
            row_coords=self.row_coords,
            sdd=self.sdd,
            eps=self.eps,
        )
        return out.cpu() if cf1_output_on_cpu else out


__all__ = ["DifferentiableCF1Curve", "DifferentiableCF1Flat"]
