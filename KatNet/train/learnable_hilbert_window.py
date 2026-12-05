"""Small interpretable learnable frequency window for the Hilbert kernel."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from KatNet.layers.frequency_windows import _build_frequency_window


def second_order_curvature(
    dense_response: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mean-square and maximum absolute second differences."""
    response = dense_response.reshape(-1)
    if response.numel() < 3:
        raise ValueError("At least three dense response samples are required")
    curvature = response[2:] - 2.0 * response[1:-1] + response[:-2]
    return curvature.square().mean(), curvature.abs().max()


class LearnableHilbertWindow(nn.Module):
    """Even, bounded window interpolated from DC-to-Nyquist frequency knots."""

    def __init__(
        self,
        n_freq_knots: int = 128,
        max_gain_change: float = 0.5,
        initial_filter_name: str = "none",
        preserve_low_frequency_knots: int = 0,
        adaptation_strength: float = 1.0,
    ):
        super().__init__()
        if n_freq_knots < 2:
            raise ValueError("n_freq_knots must be at least two")
        if not 0.0 <= float(max_gain_change) <= 1.0:
            raise ValueError("max_gain_change must be between zero and one")
        if (
            isinstance(preserve_low_frequency_knots, bool)
            or not 0 <= int(preserve_low_frequency_knots) < int(n_freq_knots)
        ):
            raise ValueError(
                "preserve_low_frequency_knots must be between zero and "
                "n_freq_knots - 1"
            )
        if not 0.0 <= float(adaptation_strength) <= 1.0:
            raise ValueError("adaptation_strength must be between zero and one")
        self.n_freq_knots = int(n_freq_knots)
        self.max_gain_change = float(max_gain_change)
        self.initial_filter_name = str(initial_filter_name)
        self.preserve_low_frequency_knots = int(preserve_low_frequency_knots)
        self.adaptation_strength = float(adaptation_strength)
        self.raw_freq_knots = nn.Parameter(torch.zeros(self.n_freq_knots))

    def modulation_knot_gains(self) -> torch.Tensor:
        """Return the learned multiplicative correction at every knot."""
        residual = self.max_gain_change * torch.tanh(self.raw_freq_knots)
        if self.preserve_low_frequency_knots:
            residual = torch.cat(
                (
                    torch.zeros_like(residual[: self.preserve_low_frequency_knots]),
                    residual[self.preserve_low_frequency_knots :],
                )
            )
        return 1.0 + self.adaptation_strength * residual

    def _base_positive_response(self, n_samples: int) -> torch.Tensor:
        length = 2 * (int(n_samples) - 1)
        base = _build_frequency_window(
            self.initial_filter_name,
            length,
            dtype=self.raw_freq_knots.dtype,
            device=self.raw_freq_knots.device,
        )
        return base[:int(n_samples)]

    def knot_gains(self) -> torch.Tensor:
        """Return the effective base-filter-times-modulation knot gains."""
        return self._base_positive_response(self.n_freq_knots) * self.modulation_knot_gains()

    def forward(self, n: int, device=None, dtype=None) -> torch.Tensor:
        """Return a length-``n`` window in FFT order with W(-f) == W(f)."""
        if int(n) < 2:
            raise ValueError("Hilbert window length must be at least two")
        modulation = self.modulation_knot_gains().view(1, 1, -1)
        modulation = F.interpolate(
            modulation, size=int(n) // 2 + 1, mode="linear", align_corners=True,
        ).view(-1)
        bins = torch.round(
            torch.abs(torch.fft.fftfreq(int(n), device=modulation.device)) * int(n)
        ).long()
        base = _build_frequency_window(
            self.initial_filter_name,
            int(n),
            dtype=self.raw_freq_knots.dtype,
            device=self.raw_freq_knots.device,
        )
        window = base * modulation[bins]
        return window.to(device=device, dtype=dtype)

    def dense_positive_response(self, n_samples: int = 1025) -> tuple[torch.Tensor, torch.Tensor]:
        """Return differentiable DC-to-Nyquist frequencies and final dense gains."""
        if int(n_samples) < 3:
            raise ValueError("n_samples must be at least three")
        modulation = F.interpolate(
            self.modulation_knot_gains().view(1, 1, -1),
            size=int(n_samples), mode="linear", align_corners=True,
        ).reshape(-1)
        dense = self._base_positive_response(int(n_samples)) * modulation
        frequency = torch.linspace(0.0, 1.0, int(n_samples), device=dense.device, dtype=dense.dtype)
        return frequency, dense

    def regularization_terms(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Legacy identity/first-difference terms retained for old checkpoints/tools."""
        gains = self.knot_gains()
        identity = torch.mean((gains - 1.0) ** 2)
        smoothness = torch.mean((gains[1:] - gains[:-1]) ** 2)
        return identity, smoothness
