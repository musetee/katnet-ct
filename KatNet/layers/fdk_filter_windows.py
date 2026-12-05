"""Shared frequency-domain apodization windows for analytical reconstruction."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


SUPPORTED_FILTERS = ("ram-lak", "shepp-logan", "cosine", "hann", "hamming")


def normalize_filter_name(filter_name: str) -> str:
    name = str(filter_name).lower().replace("_", "-")
    aliases = {
        "ramlak": "ram-lak",
        "none": "ram-lak",
        "hanning": "hann",
        "shepplogan": "shepp-logan",
    }
    name = aliases.get(name, name)
    if name not in SUPPORTED_FILTERS:
        raise ValueError(
            f"Unsupported filter_name '{filter_name}'. Choose "
            + ", ".join(SUPPORTED_FILTERS)
            + "."
        )
    return name


def build_frequency_window(filter_name: str, frequencies: Any):
    """Return a NumPy or PyTorch window matching ``frequencies``.

    The input must contain nonnegative FFT frequencies in ascending order.
    Its array/tensor type, dtype, and (for tensors) device are preserved.
    """
    name = normalize_filter_name(filter_name)

    if isinstance(frequencies, torch.Tensor):
        maximum = frequencies[-1]
        if float(maximum.item()) <= 0.0:
            raise ValueError("The filter frequency grid has no positive frequencies")
        normalized = frequencies / maximum
        if name == "ram-lak":
            window = torch.ones_like(normalized)
        elif name == "shepp-logan":
            window = torch.sinc(0.5 * normalized)
        elif name == "cosine":
            window = torch.cos(0.5 * torch.pi * normalized)
        elif name == "hann":
            window = 0.5 + 0.5 * torch.cos(torch.pi * normalized)
        else:
            window = 0.54 + 0.46 * torch.cos(torch.pi * normalized)
        return torch.clamp(window, min=0.0)

    frequency_array = np.asarray(frequencies)
    maximum = float(frequency_array[-1])
    if maximum <= 0.0:
        raise ValueError("The filter frequency grid has no positive frequencies")
    normalized = frequency_array / maximum
    if name == "ram-lak":
        window = np.ones_like(normalized)
    elif name == "shepp-logan":
        window = np.sinc(0.5 * normalized)
    elif name == "cosine":
        window = np.cos(0.5 * np.pi * normalized)
    elif name == "hann":
        window = 0.5 + 0.5 * np.cos(np.pi * normalized)
    else:
        window = 0.54 + 0.46 * np.cos(np.pi * normalized)
    return np.clip(window, 0.0, None).astype(frequency_array.dtype, copy=False)
