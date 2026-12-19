"""Conventional CF4 windows and image-domain fitting."""
from __future__ import annotations

import math
from typing import Callable, Sequence

import torch

import torch.nn.functional as F

BLACKMAN = (0.42, 0.5, 0.08)
NUTTALL = (0.355768, 0.487396, 0.144232, 0.012604)
CUTOFF_GRID = tuple(round(0.30 + 0.01 * i, 2) for i in range(71))   # 0.30, 0.31, ..., 1.00
COSINE_INIT = (1.0, 0.0, 0.0)
COSINE_LR = 0.01
COSINE_STEPS = 300

LOSS = dict(lambda_mse=2.0e-5, lambda_ssim=1.0, hu_min=-1000.0, hu_max=2000.0,
            data_range=3000.0, fov_diameter=512.0)

def _axis(n: int, dtype, device) -> torch.Tensor:
    n = int(n)
    if n < 2:
        raise ValueError("window length must be at least 2")
    return torch.linspace(-1.0, 1.0, n, dtype=dtype, device=device)


def _cosine_sum(coeffs: Sequence[float], u: torch.Tensor) -> torch.Tensor:
    return sum(c * torch.cos(k * math.pi * u) for k, c in enumerate(coeffs))


def _cutoff(coeffs, n, fc, dtype, device):
    fc = float(fc)
    if not 0.0 < fc <= 1.0:
        raise ValueError("cutoff fc must lie in (0, 1]")
    x = _axis(n, dtype, device)
    ax = torch.abs(x)
    w = torch.where(ax <= fc, _cosine_sum(coeffs, ax / fc), torch.zeros_like(ax))
    return torch.fft.ifftshift(torch.clamp(w, min=0.0))


def cutoff_blackman(n: int, fc: float, *, dtype=torch.float32, device="cpu") -> torch.Tensor:
    return _cutoff(BLACKMAN, n, fc, dtype, device)


def cutoff_nuttall(n: int, fc: float, *, dtype=torch.float32, device="cpu") -> torch.Tensor:
    return _cutoff(NUTTALL, n, fc, dtype, device)


def cosine_basis(n: int, k: int, *, dtype=torch.float32, device="cpu") -> torch.Tensor:
    """k-th basis window cos(k pi x) in FFT order (k = 0 is the all-ones 'none' window)."""
    return torch.fft.ifftshift(torch.cos(k * math.pi * _axis(n, dtype, device)))


def low_order_cosine(n: int, coeffs, *, dtype=torch.float32, device="cpu") -> torch.Tensor:
    a = torch.as_tensor(coeffs, dtype=dtype, device=device).reshape(-1)
    if a.numel() != 3:
        raise ValueError("low_order_cosine takes exactly 3 coefficients")
    return sum(a[k] * cosine_basis(n, k, dtype=dtype, device=device) for k in range(3))


class FixedWindow(torch.nn.Module):
    """Callable CF4 window ``w(n, device=, dtype=)`` for ``CF345MergedModule`` /
    ``katnet_diffct.katsevich``; ``builder(n, dtype=, device=)`` returns FFT order."""

    def __init__(self, builder: Callable, label: str):
        super().__init__()
        self.builder = builder
        self.label = str(label)

    def forward(self, n, device=None, dtype=None):
        dtype = torch.float32 if dtype is None else dtype
        return self.builder(int(n), dtype=dtype, device=device or "cpu")


def family_window(family: str, param) -> FixedWindow:
    """Window module for one frozen candidate: ('blackman'|'nuttall', fc) or ('cosine', a)."""
    if family == "blackman":
        return FixedWindow(lambda n, dtype, device: cutoff_blackman(n, param, dtype=dtype,
                                                                     device=device),
                           f"cutoff_blackman_fc{float(param):.2f}")
    if family == "nuttall":
        return FixedWindow(lambda n, dtype, device: cutoff_nuttall(n, param, dtype=dtype,
                                                                    device=device),
                           f"cutoff_nuttall_fc{float(param):.2f}")
    if family == "cosine":
        a = [float(v) for v in param]
        return FixedWindow(lambda n, dtype, device: low_order_cosine(n, a, dtype=dtype,
                                                                      device=device),
                           "low_order_cosine_" + "_".join(f"{v:+.6f}" for v in a))
    if family == "none":
        return FixedWindow(lambda n, dtype, device: torch.ones(n, dtype=dtype, device=device),
                           "none")
    raise ValueError(f"unknown window family {family!r}")


# ----------------------------------------------------------------------------- loss
def circular_fov_mask(height: int, width: int, diameter: float = 512.0, device="cpu"):
    """Pixel (x, y) inside iff (x - (W-1)/2)^2 + (y - (H-1)/2)^2 <= (d/2)^2."""
    if diameter <= 0 or diameter > min(height, width):
        raise ValueError("FOV diameter must be positive and fit in the image")
    yy = torch.arange(height, device=device, dtype=torch.float64)[:, None]
    xx = torch.arange(width, device=device, dtype=torch.float64)[None, :]
    return (yy - (height - 1) / 2.0) ** 2 + (xx - (width - 1) / 2.0) ** 2 <= (diameter / 2.0) ** 2


def _ssim_map(x: torch.Tensor, y: torch.Tensor, data_range: float) -> torch.Tensor:
    x, y = x[:, None], y[:, None]
    k = 11 if min(x.shape[-2:]) >= 11 else max(3, min(x.shape[-2:]) // 2 * 2 - 1)
    pad = k // 2
    pool = lambda t: F.avg_pool2d(t, k, stride=1, padding=pad)
    mx, my = pool(x), pool(y)
    vx = pool(x * x) - mx.square()
    vy = pool(y * y) - my.square()
    cxy = pool(x * y) - mx * my
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    num = (2 * mx * my + c1) * (2 * cxy + c2)
    den = ((mx.square() + my.square() + c1) * (vx + vy + c2)).clamp_min(1e-12)
    return (num / den)[:, 0]


def katnet_image_loss(pred_hu, target_hu, mask, *, lambda_mse=LOSS["lambda_mse"],
                      lambda_ssim=LOSS["lambda_ssim"], hu_min=LOSS["hu_min"],
                      hu_max=LOSS["hu_max"], data_range=LOSS["data_range"]):
    """Image-domain loss on (S, H, W) HU slices; returns (total, {'mse', 'ssim'}).

    'ssim' is the mean of 1 - SSIM over FOV pixels. Both terms are means over all FOV pixels
    of all slices, i.e. the slice-weighted mean used for validation records.
    """
    p = pred_hu.clamp(hu_min, hu_max)
    t = target_hu.clamp(hu_min, hu_max)
    m = torch.as_tensor(mask, device=p.device, dtype=torch.bool).expand_as(p)
    mse = F.mse_loss(p.masked_select(m), t.masked_select(m))
    structural = torch.where(m, p, t.detach())
    one_minus_ssim = (1.0 - _ssim_map(structural, t, data_range)).masked_select(m).mean()
    return lambda_mse * mse + lambda_ssim * one_minus_ssim, {"mse": mse, "ssim": one_minus_ssim}


def fit_cosine_on_basis(R0, R1, R2, target, mask, *, init=COSINE_INIT, lr=COSINE_LR,
                        steps=COSINE_STEPS, hu_offset=-1000.0, slice_chunk=8,
                        loss_kwargs=None):
    """Fit (a0, a1, a2) of the low-order cosine window by full-batch Adam on the historical
    loss, using exact linearity: prediction = a0 R0 + a1 R1 + a2 R2 + hu_offset.

    R0..R2 and target are (S, H, W) tensors (basis images in HU before subtracting 1000); slices of all
    training patients are concatenated along S. Gradients are accumulated over slice chunks,
    which gives the same full-batch objective because every slice has the same FOV pixel
    count. Returns dict(coeffs, loss, history).
    """
    kw = dict(loss_kwargs or {})
    basis = (R0, R1, R2)
    S = int(target.shape[0])
    if any(b.shape != target.shape for b in basis):
        raise ValueError("basis and target shapes differ")
    a = torch.tensor(init, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([a], lr=float(lr))
    chunks = [(s, min(s + int(slice_chunk), S)) for s in range(0, S, int(slice_chunk))]

    def objective(backward: bool) -> float:
        total = 0.0
        for s, e in chunks:
            ac = a.to(device=target.device, dtype=target.dtype)
            pred = ac[0] * R0[s:e] + ac[1] * R1[s:e] + ac[2] * R2[s:e] + hu_offset
            loss, _ = katnet_image_loss(pred, target[s:e], mask, **kw)
            part = loss * ((e - s) / S)
            if backward:
                part.backward()
            total += float(part.detach())
        return total

    history = []
    for _ in range(int(steps)):
        opt.zero_grad()
        history.append(objective(True))
        opt.step()
    with torch.no_grad():
        final = objective(False)
    return {"coeffs": [float(v) for v in a.detach()], "loss": final, "history": history,
            "init": list(init), "lr": float(lr), "steps": int(steps)}


def argmin_grid(values: Sequence[float], grid: Sequence[float] = CUTOFF_GRID):
    """Training-loss grid minimum (first occurrence) and whether the minimum is shared."""
    if len(values) != len(grid) or not all(math.isfinite(v) for v in values):
        raise ValueError("grid losses must be finite and match the grid")
    best = min(values)
    hits = [i for i, v in enumerate(values) if v == best]
    return {"fc": float(grid[hits[0]]), "loss": float(best), "index": hits[0],
            "tied_on_training_loss": len(hits) > 1}


def fit_candidates(reconstruct, target, mask):
    """Fit on training slices. reconstruct(window) returns unclipped HU, shape (S,H,W)."""
    def images(window):
        with torch.no_grad():
            pred = reconstruct(window)
        if pred.shape != target.shape or not torch.isfinite(pred).all():
            raise ValueError("invalid training reconstruction")
        return pred.detach()

    candidates = {}
    for family in ("blackman", "nuttall"):
        losses = [float(katnet_image_loss(images(family_window(family, fc)), target, mask)[0])
                  for fc in CUTOFF_GRID]
        candidates[family] = argmin_grid(losses)["fc"]
    basis = [images(family_window("cosine", row)) + 1000 for row in torch.eye(3)]
    result = fit_cosine_on_basis(*basis, target.detach(), mask)
    if not math.isfinite(result["loss"]):
        raise ValueError("invalid cosine fit")
    candidates["cosine"] = result["coeffs"]
    return candidates
