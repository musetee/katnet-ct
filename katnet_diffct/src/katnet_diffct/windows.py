"""Frequency-domain apodization windows for Katsevich CF4 Hilbert filtering."""

from __future__ import annotations

import re

import torch


def _sinc(x: torch.Tensor) -> torch.Tensor:
    return torch.where(
        torch.abs(x) < 1e-8,
        torch.ones_like(x),
        torch.sin(torch.pi * x) / (torch.pi * x),
    )


def build_frequency_window(
    filter_name: str,
    length: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Build an ASTRA-style frequency-domain apodization window.

    The returned tensor has length ``length`` in FFT coefficient order so it
    multiplies ``torch.fft.fft(...)`` directly.
    """
    length_int = int(length)
    if length_int < 2:
        raise ValueError(f"Window length must be at least 2, got {length_int}")

    name = str(filter_name).lower().replace("_", "-")
    aliases = {
        "ramlak": "ram-lak",
        "ram-lak": "ram-lak",
        "shepp": "shepp-logan",
        "shepplogan": "shepp-logan",
        "hanning": "hann",
        "tuckey": "tukey",
        "bartlett": "triangular",
        "barlett-hann": "bartlett-hann",
        "bartlett-hanning": "bartlett-hann",
        "blackmanharris": "blackman-harris",
        "blackmannuttall": "blackman-nuttall",
        "flattop": "flat-top",
        "highpasshann": "high-pass-hann",
        "highpasscosine": "high-pass-cosine",
        "bandpasshann": "band-pass-hann",
        "bandpasscosine": "band-pass-cosine",
        "high-shelf": "high-pass-step",
        "highpassstep": "high-pass-step",
        "low-shelf": "low-pass-step",
        "lowpassstep": "low-pass-step",
    }
    name = aliases.get(name, name)

    # Optional normalized characteristic frequency encoded in the name:
    # ``-03`` -> 0.3, ``-025`` -> 0.25. For band-pass windows this is the
    # peak; for high-pass windows it is the half-gain cutoff.
    characteristic_frequency = 0.5
    low_frequency_gain = 0.5
    high_frequency_gain = 0.5
    step_gain_match = re.fullmatch(
        r"(high-pass-step|high-shelf|low-pass-step|low-shelf)-(0\d+)-gain-(0\d+)",
        name,
    )
    frequency_match = (
        None
        if step_gain_match is not None
        else re.fullmatch(
            r"(high-pass-(?:hann|cosine|step)|high-shelf|low-pass-step|low-shelf|band-pass-(?:hann|cosine))-(0\d+)",
            name,
        )
    )
    if step_gain_match is not None:
        requested_step = step_gain_match.group(1)
        name = (
            "low-pass-step"
            if requested_step in {"low-pass-step", "low-shelf"}
            else "high-pass-step"
        )
        characteristic_frequency = float(f"0.{step_gain_match.group(2)[1:]}")
        shelf_gain = float(f"0.{step_gain_match.group(3)[1:]}")
        if name == "low-pass-step":
            high_frequency_gain = shelf_gain
        else:
            low_frequency_gain = shelf_gain
        if not 0.0 < characteristic_frequency < 1.0:
            raise ValueError(
                f"The frequency suffix in '{filter_name}' must specify a value in (0, 1)"
            )
        if name == "high-pass-step" and not 0.0 < shelf_gain < 1.0:
            raise ValueError(
                f"The gain suffix in '{filter_name}' must specify a value in (0, 1) "
                "for a DC-preserving high-pass step"
            )
        if name == "low-pass-step" and not 0.0 <= shelf_gain < 1.0:
            raise ValueError(
                f"The gain suffix in '{filter_name}' must specify a value in [0, 1)"
            )
    elif frequency_match is not None:
        name = frequency_match.group(1)
        if name == "high-shelf":
            name = "high-pass-step"
        elif name == "low-shelf":
            name = "low-pass-step"
        characteristic_frequency = float(f"0.{frequency_match.group(2)[1:]}")
        if not 0.0 < characteristic_frequency < 1.0:
            raise ValueError(
                f"The frequency suffix in '{filter_name}' must specify a value in (0, 1); "
                "for example, -03 means 0.3 and -025 means 0.25"
            )

    if name in {"none", "ram-lak"}:
        return torch.ones(length_int, dtype=dtype, device=device)

    x = torch.linspace(-1.0, 1.0, length_int, dtype=dtype, device=device)
    ax = torch.abs(x)

    if name == "shepp-logan":
        window_centered = _sinc(0.5 * x)
    elif name == "cosine":
        window_centered = torch.cos(0.5 * torch.pi * x)
    elif name == "hamming":
        window_centered = 0.54 + 0.46 * torch.cos(torch.pi * x)
    elif name == "hann":
        window_centered = 0.5 + 0.5 * torch.cos(torch.pi * x)
    elif name == "tukey":
        alpha = 0.5
        window_centered = torch.ones_like(x)
        taper = ax > (1.0 - alpha)
        window_centered[taper] = 0.5 * (
            1.0 + torch.cos(torch.pi * (ax[taper] - 1.0 + alpha) / alpha)
        )
    elif name == "lanczos":
        window_centered = _sinc(x)
    elif name == "triangular":
        window_centered = 1.0 - ax
    elif name == "gaussian":
        sigma = 0.4
        window_centered = torch.exp(-0.5 * (x / sigma) ** 2)
    elif name == "bartlett-hann":
        window_centered = 0.62 - 0.48 * ax + 0.38 * torch.cos(torch.pi * x)
    elif name == "blackman":
        window_centered = (
            0.42
            + 0.5 * torch.cos(torch.pi * x)
            + 0.08 * torch.cos(2.0 * torch.pi * x)
        )
    elif name == "nuttall":
        window_centered = (
            0.355768
            + 0.487396 * torch.cos(torch.pi * x)
            + 0.144232 * torch.cos(2.0 * torch.pi * x)
            + 0.012604 * torch.cos(3.0 * torch.pi * x)
        )
    elif name == "blackman-harris":
        window_centered = (
            0.35875
            + 0.48829 * torch.cos(torch.pi * x)
            + 0.14128 * torch.cos(2.0 * torch.pi * x)
            + 0.01168 * torch.cos(3.0 * torch.pi * x)
        )
    elif name == "blackman-nuttall":
        window_centered = (
            0.3635819
            + 0.4891775 * torch.cos(torch.pi * x)
            + 0.1365995 * torch.cos(2.0 * torch.pi * x)
            + 0.0106411 * torch.cos(3.0 * torch.pi * x)
        )
    elif name == "flat-top":
        window_centered = (
            0.21557895
            + 0.41663158 * torch.cos(torch.pi * x)
            + 0.277263158 * torch.cos(2.0 * torch.pi * x)
            + 0.083578947 * torch.cos(3.0 * torch.pi * x)
            + 0.006947368 * torch.cos(4.0 * torch.pi * x)
        )
    elif name == "kaiser":
        window_centered = torch.kaiser_window(
            length_int,
            periodic=False,
            beta=8.6,
            dtype=dtype,
            device=device,
        )
    elif name == "parzen":
        window_centered = torch.zeros_like(x)
        first = ax <= 0.5
        second = (ax > 0.5) & (ax <= 1.0)
        window_centered[first] = 1.0 - 6.0 * ax[first] ** 2 + 6.0 * ax[first] ** 3
        window_centered[second] = 2.0 * (1.0 - ax[second]) ** 3
    elif name == "high-pass-hann":
        below = ax <= characteristic_frequency
        window_centered = torch.empty_like(ax)
        left = ax[below] / characteristic_frequency
        right = (ax[~below] - characteristic_frequency) / (1.0 - characteristic_frequency)
        window_centered[below] = 0.5 * (1.0 - torch.cos(0.5 * torch.pi * left))
        window_centered[~below] = 0.5 + 0.5 * torch.sin(0.5 * torch.pi * right)
    elif name == "high-pass-cosine":
        below = ax <= characteristic_frequency
        window_centered = torch.empty_like(ax)
        left = ax[below] / characteristic_frequency
        right = (ax[~below] - characteristic_frequency) / (1.0 - characteristic_frequency)
        window_centered[below] = 0.5 * torch.sin(0.5 * torch.pi * left)
        window_centered[~below] = 1.0 - 0.5 * torch.cos(0.5 * torch.pi * right)
    elif name == "high-pass-step":
        window_centered = torch.where(
            ax <= characteristic_frequency,
            torch.ones_like(ax),
            torch.full_like(ax, 1.0 / low_frequency_gain),
        )
    elif name == "low-pass-step":
        window_centered = torch.where(
            ax <= characteristic_frequency,
            torch.ones_like(ax),
            torch.full_like(ax, high_frequency_gain),
        )
    elif name == "band-pass-hann":
        below = ax <= characteristic_frequency
        window_centered = torch.empty_like(ax)
        left = ax[below] / characteristic_frequency
        right = (ax[~below] - characteristic_frequency) / (1.0 - characteristic_frequency)
        window_centered[below] = 0.5 - 0.5 * torch.cos(torch.pi * left)
        window_centered[~below] = 0.5 + 0.5 * torch.cos(torch.pi * right)
    elif name == "band-pass-cosine":
        below = ax <= characteristic_frequency
        window_centered = torch.empty_like(ax)
        left = ax[below] / characteristic_frequency
        right = (ax[~below] - characteristic_frequency) / (1.0 - characteristic_frequency)
        window_centered[below] = torch.sin(0.5 * torch.pi * left)
        window_centered[~below] = torch.cos(0.5 * torch.pi * right)
    else:
        supported = (
            "ram-lak, shepp-logan, cosine, hamming, hann, tukey, lanczos, "
            "triangular, gaussian, bartlett-hann, blackman, nuttall, "
            "blackman-harris, blackman-nuttall, flat-top, kaiser, parzen, "
            "high-pass-hann, high-pass-cosine, high-pass-step, low-pass-step, "
            "band-pass-hann, band-pass-cosine, and frequency-suffixed forms "
            "such as high-pass-hann-03, high-pass-step-05, "
            "high-pass-step-05-gain-04, low-pass-step-05-gain-04, "
            "high-shelf-05, low-shelf-05, or band-pass-hann-07, none"
        )
        raise ValueError(
            f"Unsupported filter_name '{filter_name}'. Supported filters: {supported}"
        )

    window_centered = torch.clamp(window_centered, min=0.0)
    # Use ifftshift (not fftshift) so odd-length windows (2*L - 1 in CF4) place
    # DC (x = 0) at bin 0 and preserve exact Hermitian symmetry W[k] == W[N - k].
    return torch.fft.ifftshift(window_centered)


# Internal alias preserved for legacy callers.
_build_frequency_window = build_frequency_window

__all__ = ["build_frequency_window", "_build_frequency_window"]
