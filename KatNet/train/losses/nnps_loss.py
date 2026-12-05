"""Differentiable radial normalized-noise-power-spectrum loss."""

from __future__ import annotations

import math

import torch
from torch import nn


class DifferentiableNNPSLoss(nn.Module):
    """Compare radial nNPS curves from matching rectangular ROIs.

    Inputs are CT volumes shaped ``(z, y, x)``. The spectrum is averaged over
    z before radial averaging, consistent with :mod:`evaluation.nps`.
    """

    def __init__(
        self,
        detrend: str = "mean",
        window: str = "hann",
        pixel_spacing_mm: tuple[float, float] = (1.0, 1.0),
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        if detrend not in {"mean", "linear"}:
            raise ValueError("detrend must be 'mean' or 'linear'")
        if window not in {"hann", "none"}:
            raise ValueError("window must be 'hann' or 'none'")
        if len(pixel_spacing_mm) != 2 or min(map(float, pixel_spacing_mm)) <= 0:
            raise ValueError("pixel_spacing_mm must contain two positive values")
        self.detrend = detrend
        self.window = window
        self.pixel_spacing_mm = tuple(map(float, pixel_spacing_mm))
        self.eps = float(eps)

    @staticmethod
    def _crop(volume: torch.Tensor, roi: tuple[int, int, int, int]) -> torch.Tensor:
        if volume.ndim != 3:
            raise ValueError(f"nNPS input must have shape (z, y, x), got {tuple(volume.shape)}")
        x, y, width, height = map(int, roi)
        if min(x, y) < 0 or min(width, height) <= 0:
            raise ValueError(f"Invalid nNPS ROI: {roi}")
        if y + height > volume.shape[-2] or x + width > volume.shape[-1]:
            raise ValueError(f"nNPS ROI {roi} exceeds image shape {tuple(volume.shape[-2:])}")
        return volume[:, y:y + height, x:x + width]

    def _detrend(self, patch: torch.Tensor) -> torch.Tensor:
        if self.detrend == "mean":
            return patch - patch.mean(dim=(-2, -1), keepdim=True)
        height, width = patch.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.arange(height, device=patch.device, dtype=patch.dtype),
            torch.arange(width, device=patch.device, dtype=patch.dtype),
            indexing="ij",
        )
        design = torch.stack((torch.ones_like(xx), xx, yy), dim=-1).reshape(-1, 3)
        pseudo_inverse = torch.linalg.pinv(design)
        flat = patch.reshape(patch.shape[0], -1)
        coefficients = flat @ pseudo_inverse.T
        trend = coefficients @ design.T
        return (flat - trend).reshape_as(patch)

    def curves(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        roi: tuple[int, int, int, int] | list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if prediction.shape != target.shape:
            raise ValueError("Prediction and target shapes must match for nNPS")
        roi_tuple = tuple(map(int, roi))
        pred = self._detrend(self._crop(prediction, roi_tuple))
        ref = self._detrend(self._crop(target, roi_tuple))
        height, width = pred.shape[-2:]
        if self.window == "hann":
            wy = torch.hann_window(height, periodic=False, device=pred.device, dtype=pred.dtype)
            wx = torch.hann_window(width, periodic=False, device=pred.device, dtype=pred.dtype)
            weights = wy[:, None] * wx[None, :]
        else:
            weights = torch.ones((height, width), device=pred.device, dtype=pred.dtype)
        pred_power = torch.fft.fftshift(
            torch.fft.fft2(pred * weights, dim=(-2, -1)), dim=(-2, -1)
        ).abs().square().mean(dim=0)
        ref_power = torch.fft.fftshift(
            torch.fft.fft2(ref * weights, dim=(-2, -1)), dim=(-2, -1)
        ).abs().square().mean(dim=0)

        dy, dx = self.pixel_spacing_mm
        fy = torch.fft.fftshift(torch.fft.fftfreq(height, d=dy, device=pred.device))
        fx = torch.fft.fftshift(torch.fft.fftfreq(width, d=dx, device=pred.device))
        radius = torch.sqrt(fy[:, None].square() + fx[None, :].square())
        step = min(1.0 / (height * dy), 1.0 / (width * dx))
        maximum = min(0.5 / dy, 0.5 / dx)
        bin_count = max(1, math.ceil(maximum / step))
        indices = torch.floor(radius / step).long().clamp(max=bin_count)
        valid = indices < bin_count
        counts = torch.zeros(bin_count, device=pred.device, dtype=pred.dtype)
        counts.scatter_add_(0, indices[valid], torch.ones_like(radius[valid]))

        def radial(power: torch.Tensor) -> torch.Tensor:
            result = torch.zeros(bin_count, device=power.device, dtype=power.dtype)
            result.scatter_add_(0, indices[valid], power[valid])
            result = result / counts.clamp_min(1.0)
            return result / result.sum().clamp_min(self.eps)

        frequency = (torch.arange(bin_count, device=pred.device, dtype=pred.dtype) + 0.5) * step
        return frequency, radial(pred_power), radial(ref_power)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        roi: tuple[int, int, int, int] | list[int],
    ) -> torch.Tensor:
        _, predicted, reference = self.curves(prediction, target, roi)
        return torch.mean((predicted - reference).square())
