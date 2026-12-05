"""Physics-constrained regularization for a dense reconstruction window."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..learnable_hilbert_window import second_order_curvature


class FilterRegularizationLoss(nn.Module):
    """Anchor low frequencies and penalize curvature of the actual dense window."""

    def __init__(
        self,
        *,
        anchor_enabled: bool = True,
        anchor_weight: float = 1.0e-2,
        anchor_cutoff: float = 0.15,
        anchor_norm: str = "l2",
        smooth_enabled: bool = True,
        smooth_weight: float = 1.0e-3,
    ) -> None:
        super().__init__()
        if anchor_weight < 0 or smooth_weight < 0:
            raise ValueError("Filter-loss weights must be nonnegative")
        if not 0.0 <= anchor_cutoff <= 1.0:
            raise ValueError("anchor_cutoff must be in [0, 1]")
        if anchor_norm not in {"l1", "l2"}:
            raise ValueError("anchor_norm must be 'l1' or 'l2'")
        self.anchor_enabled = bool(anchor_enabled)
        self.anchor_weight = float(anchor_weight)
        self.anchor_cutoff = float(anchor_cutoff)
        self.anchor_norm = anchor_norm
        self.smooth_enabled = bool(smooth_enabled)
        self.smooth_weight = float(smooth_weight)

    def forward(
        self,
        window: torch.Tensor,
        normalized_frequency: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        window = window.reshape(-1)
        normalized_frequency = normalized_frequency.reshape(-1).to(
            device=window.device, dtype=window.dtype,
        )
        if window.shape != normalized_frequency.shape:
            raise ValueError("window and normalized_frequency must have the same shape")
        if window.numel() < 3:
            raise ValueError("At least three dense window samples are required")
        if not torch.isfinite(window).all():
            raise FloatingPointError("The learned frequency window contains NaN or Inf")

        zero = window.new_zeros(())
        anchor = zero
        if self.anchor_enabled:
            low_frequency = normalized_frequency.abs() <= self.anchor_cutoff
            if not torch.any(low_frequency):
                raise ValueError("The anchor cutoff selected no frequency samples")
            anchor_error = window[low_frequency] - 1.0
            anchor = (
                anchor_error.abs().mean()
                if self.anchor_norm == "l1"
                else anchor_error.square().mean()
            )

        curvature, max_abs_curvature = second_order_curvature(window)
        smooth = curvature if self.smooth_enabled else zero
        weighted_anchor = self.anchor_weight * anchor
        weighted_smooth = self.smooth_weight * smooth
        total = weighted_anchor + weighted_smooth
        if not torch.isfinite(total):
            raise FloatingPointError("The physics-constrained filter loss is NaN or Inf")
        return {
            "total": total,
            "anchor": anchor,
            "smooth": smooth,
            "weighted_anchor": weighted_anchor,
            "weighted_smooth": weighted_smooth,
            "max_abs_curvature": max_abs_curvature,
        }
