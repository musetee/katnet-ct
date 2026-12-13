"""Two-helix treatment of an alternating flying focal spot for Katsevich reconstruction.

With a z flying focal spot the source alternates view by view between two
positions, so the even and the odd views each lie on a helix of their own
(same pitch, different radius, z offset and start angle). Katsevich's formula
is exact on each of them. This module splits a scan into those two sub-helices,
resamples each view from the physical detector (a cylinder about the nominal
focus) to a cylindrical detector about the shifted source, and returns one
geometry per sub-helix that the unchanged Katsevich pipeline can reconstruct.
The reconstruction of the scan is the mean of the two volumes.

Conventions are those of ``KatNet.baseline.recon_sirt.build_projector``: the
source of a view is ``shifted_source(sod, angle, z, dphi, -dz, drho)`` and the
detector does not move with the focal spot.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from KatNet._dicom_ct_pd import ensure_dicom_ct_pd_importable

ensure_dicom_ct_pd_importable()

from dicom_ct_pd.ffs_geometry import (  # noqa: E402
    FocalSpotGeometryError,
    check_alternating_offsets,
    check_uniform_helix,
    physical_coordinates_np,
    reconstruction_radius,
    resampling_indices_np,
    sub_helix_geometry,
    view_offsets,
)

logger = logging.getLogger(__name__)

MODES = ("nominal", "split", "split-smoothed", "two-helix")
_INDEX_TOLERANCE = 1.0e-3  # pixels; coordinates are stored as float32


@dataclass(frozen=True)
class SubHelix:
    views: np.ndarray
    offsets: tuple[float, float, float]
    geometry: SimpleNamespace
    sinogram: torch.Tensor
    report: dict


def physical_coordinates(geometry: SimpleNamespace, offset, beta, row):
    """Physical detector coordinates hit by rays of the source-centred (virtual) detector.

    Thin PyTorch tensor wrapper over :func:`dicom_ct_pd.ffs_geometry.physical_coordinates_np`.
    """
    beta_t = torch.as_tensor(beta, dtype=torch.float64)
    row_t = torch.as_tensor(row, dtype=torch.float64)
    alpha_np, height_np = physical_coordinates_np(
        geometry,
        offset,
        beta_t.detach().cpu().numpy(),
        row_t.detach().cpu().numpy(),
    )
    return (
        torch.as_tensor(alpha_np, dtype=torch.float64, device=beta_t.device),
        torch.as_tensor(height_np, dtype=torch.float64, device=row_t.device),
    )


def resampling_indices(geometry: SimpleNamespace, offset) -> tuple[torch.Tensor, torch.Tensor]:
    """Fractional physical (column, row) indices of every virtual detector pixel, each ``(rows, cols)``."""
    col_np, row_np = resampling_indices_np(geometry, offset)
    return torch.from_numpy(col_np), torch.from_numpy(row_np)


def _resample(views: torch.Tensor, col_index: torch.Tensor, row_index: torch.Tensor, chunk: int = 128) -> torch.Tensor:
    rows, cols = views.shape[1:]
    grid = torch.stack((2.0 * col_index / (cols - 1) - 1.0, 2.0 * row_index / (rows - 1) - 1.0), -1).float()[None]
    out = torch.empty_like(views)
    for start in range(0, views.shape[0], chunk):
        block = views[start:start + chunk, None]
        out[start:start + chunk] = F.grid_sample(block, grid.expand(block.shape[0], -1, -1, -1), mode="bilinear",
                                                 padding_mode="border", align_corners=True)[:, 0]
    return out


def _matched_kernel(fraction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Outer and inner weights of the symmetric 5-tap filter that smooths like a linear interpolation.

    For a fractional offset f the filter (b, a, 1 - 2a - 2b, a, b) has the
    low-frequency response of linear interpolation to second order
    (a + 4b = f (1 - f) / 2) and its white-noise gain (sum of squared weights
    1 - 2 f (1 - f)), but no shift.
    """
    m = 0.5 * fraction * (1.0 - fraction)
    b = (-(12.0 - 40.0 * m) + torch.sqrt((12.0 - 40.0 * m) ** 2 - 1680.0 * m * m)) / 140.0
    return b, m - 4.0 * b


def _smooth(views: torch.Tensor, col_index: torch.Tensor, row_index: torch.Tensor, chunk: int = 128) -> torch.Tensor:
    """Smooth each view as bilinear resampling at these indices would, without moving it."""
    out = torch.empty_like(views)
    kernels = [(_matched_kernel((index - index.floor()).float()), axis)
               for index, axis in ((col_index, 2), (row_index, 1))]
    for start in range(0, views.shape[0], chunk):
        block = views[start:start + chunk]
        for (b, a), axis in kernels:
            pad = (2, 2, 0, 0) if axis == 2 else (0, 0, 2, 2)
            wide = F.pad(block[:, None], pad, mode="replicate")[:, 0]
            size = block.shape[axis]
            tap = lambda k: wide.narrow(axis, k, size)
            block = b * (tap(0) + tap(4)) + a * (tap(1) + tap(3)) + (1.0 - 2.0 * a - 2.0 * b) * tap(2)
        out[start:start + chunk] = block
    return out


def edge_report(sub: SimpleNamespace, col_index: torch.Tensor, row_index: torch.Tensor, fov_radius: float) -> dict:
    """Which virtual samples had no physical data, and whether the reconstruction uses them.

    Condition 1: every column outside the physical detector only sees rays
    outside ``fov_radius``. Condition 2: the filtering lines through the
    Tam-Danielsson window of ``fov_radius`` (the pipeline's
    ``_build_wk_index_map``, curve mode) stay off rows outside the physical
    detector, with both bilinear neighbours.
    """
    rows, cols = row_index.shape
    column_flag = (col_index[0] < -_INDEX_TOLERANCE) | (col_index[0] > cols - 1 + _INDEX_TOLERANCE)
    row_flag = (row_index < -_INDEX_TOLERANCE) | (row_index > rows - 1 + _INDEX_TOLERANCE)
    radius, distance = float(sub.sod), float(sub.sdd)
    beta = torch.as_tensor(np.asarray(sub.col_coords, dtype=np.float64))
    ray_radius = radius * beta.sin().abs()
    condition_1 = bool((ray_radius[column_flag] > fov_radius).all())
    report = {
        "fov_radius_mm": float(fov_radius),
        "column_flagged": torch.nonzero(column_flag).flatten().tolist(),
        "row_flagged_rows": torch.nonzero(row_flag.any(1)).flatten().tolist(),
        "row_flagged_samples": int(row_flag.sum()),
        "flagged_ray_radius_min_mm": float(ray_radius[column_flag].min()) if column_flag.any() else None,
        "condition_1": condition_1,
    }
    if fov_radius >= radius:
        report.update(condition_2=False, filtering_row_range=None)
        return report
    psi_max = 0.5 * math.pi + math.asin(fov_radius / radius)
    psi = torch.as_tensor(np.asarray(sub.psi_list, dtype=np.float64))
    psi = torch.cat((psi[psi.abs() <= psi_max], torch.tensor([-psi_max, psi_max], dtype=torch.float64)))
    small = psi.abs() < 1.0e-4
    safe_psi = torch.where(small, torch.ones_like(psi), psi)
    psi_over_tan = torch.where(small, 1.0 - psi * psi / 3.0, safe_psi / safe_psi.tan())
    scale = distance * float(sub.pitch_per_turn_orig) / (2.0 * math.pi * radius)
    row_origin = float(np.asarray(sub.row_coords, dtype=np.float64)[0])
    keep = ~column_flag
    low, high, clean = math.inf, -math.inf, True
    for shift, neighbour in ((0.0, keep), (0.5 * float(sub.detector_psize_u), keep & torch.roll(keep, -1))):
        angle = (beta + shift)[neighbour]
        index = scale * (psi[:, None] * angle.cos() + psi_over_tan[:, None] * angle.sin())
        index = (index - row_origin) / float(sub.detector_psize_w)
        low, high = min(low, float(index.min())), max(high, float(index.max()))
        base = index.floor().long()
        for step in (0, 1):
            row = (base + step).clamp(0, rows - 1)
            column = torch.nonzero(neighbour).flatten()[None, :].expand_as(row)
            clean &= not bool(row_flag[row, column].any())
            if shift:
                clean &= not bool(row_flag[row, (column + 1).clamp(max=cols - 1)].any())
    report.update(condition_2=clean, filtering_row_range=(low, high))
    return report


def sub_helices(sinogram, geometry: SimpleNamespace, offsets: np.ndarray, *, mode: str = "two-helix",
                fov_radius: float | None = None, strict: bool = True) -> list[SubHelix]:
    """Split a scan ``(views, rows, cols)`` into its two focal-position helices.

    ``mode="two-helix"`` moves each sub-helix to its focal position and
    resamples its views. The other modes are controls on the nominal helix:
    ``"split"`` only splits (halved angular sampling), ``"split-smoothed"``
    also smooths each view as the resampling of ``"two-helix"`` would, without
    moving it (same split, same smoothing, no geometry correction). With
    ``strict`` an edge condition that fails raises ``FocalSpotGeometryError``.
    """
    if mode not in MODES[1:]:
        raise ValueError(f"mode must be one of {MODES[1:]}")
    sinogram = torch.as_tensor(sinogram)
    offsets = np.asarray(offsets, dtype=np.float64)
    if sinogram.ndim != 3 or offsets.shape != (sinogram.shape[0], 3):
        raise ValueError("sinogram must be (views, rows, cols) with one (dphi, dz, drho) row per view")
    if mode != "split":
        check_alternating_offsets(offsets)
    focal = offsets
    if mode != "two-helix":
        offsets = np.zeros_like(offsets)
    if fov_radius is None:
        fov_radius = reconstruction_radius(geometry)
    parts = []
    for parity in (0, 1):
        views = np.arange(parity, sinogram.shape[0], 2)
        offset = tuple(float(v) for v in np.median(offsets[views], axis=0))
        sub = sub_helix_geometry(geometry, views, offset)
        data = sinogram[parity::2].to(torch.float32).clone()
        col_index, row_index = resampling_indices(geometry, offset)
        report = edge_report(sub, col_index, row_index, fov_radius)
        report["edge_column_max"] = float(data[:, :, [0, -1]].abs().max())
        triples, group = np.unique(focal[views], axis=0, return_inverse=True)
        if len(triples) > 16:
            raise FocalSpotGeometryError(f"{len(triples)} different focal positions in one sub-helix")
        for index, triple in enumerate(triples):
            if mode == "split" or not triple.any():
                continue
            member = torch.as_tensor(np.flatnonzero(group.reshape(-1) == index))
            change = _resample if mode == "two-helix" else _smooth
            data[member] = change(data[member], *resampling_indices(geometry, triple))
        logger.info("Sub-helix %d: %d views, dphi %.6g rad, dz %.4g mm, drho %.4g mm; no physical data in columns %s "
                    "and rows %s; conditions %s / %s (radius %.1f mm)", parity, views.size, *offset,
                    report["column_flagged"], report["row_flagged_rows"], report["condition_1"],
                    report["condition_2"], fov_radius)
        if strict and not (report["condition_1"] and report["condition_2"]):
            raise FocalSpotGeometryError(
                f"Sub-helix {parity}: the reconstruction of radius {fov_radius:.1f} mm would use detector samples "
                f"without physical data (condition 1 {report['condition_1']}, condition 2 {report['condition_2']})")
        parts.append(SubHelix(views, offset, sub, data, report))
    return parts


__all__ = ["FocalSpotGeometryError", "MODES", "SubHelix", "check_alternating_offsets", "check_uniform_helix",
           "edge_report", "physical_coordinates", "reconstruction_radius", "resampling_indices", "sub_helices",
           "sub_helix_geometry", "view_offsets"]
