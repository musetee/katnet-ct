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

logger = logging.getLogger(__name__)

MODES = ("nominal", "split", "split-smoothed", "two-helix")
_INDEX_TOLERANCE = 1.0e-3  # pixels; coordinates are stored as float32


class FocalSpotGeometryError(ValueError):
    """The scan does not meet an assumption of the two-helix reconstruction."""


@dataclass(frozen=True)
class SubHelix:
    views: np.ndarray
    offsets: tuple[float, float, float]
    geometry: SimpleNamespace
    sinogram: torch.Tensor
    report: dict


def view_offsets(proj_parser, views: int, *, reverse_views: bool = False) -> np.ndarray:
    """``(views, 3)`` array of (dphi [rad], dz [mm], drho [mm]) in the view order of the geometry."""
    columns = []
    for name in ("dangles", "dz", "drho"):
        values = np.asarray(getattr(proj_parser, name, np.zeros(views)), dtype=np.float64)
        if values.shape != (views,) or not np.isfinite(values).all():
            raise ValueError(f"FFS {name} must contain one finite shift per view")
        columns.append(values[::-1] if reverse_views else values)
    return np.stack(columns, axis=1)


def check_alternating_offsets(offsets: np.ndarray, *, position_tolerance: float = 1.0e-4,
                              dphi_tolerance: float = 1.0e-5) -> None:
    """Require two (dz, drho) pairs alternating with period 2 and a nearly constant dphi."""
    offsets = np.asarray(offsets, dtype=np.float64)
    if offsets.ndim != 2 or offsets.shape[1] != 3 or offsets.shape[0] < 4:
        raise FocalSpotGeometryError("offsets must have shape (views >= 4, 3)")
    problems = []
    for parity in (0, 1):
        spread = np.ptp(offsets[parity::2, 1:], axis=0)
        if (spread > position_tolerance).any():
            problems.append(f"(dz, drho) of the {'even' if parity == 0 else 'odd'} views vary by "
                            f"{spread[0]:.3g}, {spread[1]:.3g} mm (tolerance {position_tolerance:g})")
    step = np.abs(np.median(offsets[0::2, 1:], axis=0) - np.median(offsets[1::2, 1:], axis=0))
    if (step <= position_tolerance).all():
        problems.append("even and odd views have the same (dz, drho): no alternating focal spot")
    if np.ptp(offsets[:, 0]) >= dphi_tolerance:
        problems.append(f"dphi varies by {np.ptp(offsets[:, 0]):.3g} rad (tolerance {dphi_tolerance:g})")
    if problems:
        raise FocalSpotGeometryError("Not a two-position flying focal spot: " + "; ".join(problems))


def check_uniform_helix(angles: np.ndarray, z_positions: np.ndarray, *, angle_tolerance: float = 1.0e-6,
                        z_tolerance: float = 0.1) -> None:
    """Require a constant nominal angle step and z linear in the angle.

    Header table positions are quantised (0.01 mm in the Mayo data) and wander
    by a few hundredths of a millimetre about the line, hence the z tolerance.
    """
    angles = np.unwrap(np.asarray(angles, dtype=np.float64))
    z_positions = np.asarray(z_positions, dtype=np.float64)
    if angles.shape != z_positions.shape or angles.size < 3:
        raise FocalSpotGeometryError("angles and z positions must have the same length (>= 3)")
    steps = np.diff(angles)
    problems = []
    if np.ptp(steps) > angle_tolerance:
        problems.append(f"nominal angle step varies by {np.ptp(steps):.3g} rad (tolerance {angle_tolerance:g})")
    residual = z_positions - np.polyval(np.polyfit(angles, z_positions, 1), angles)
    if np.abs(residual).max() > z_tolerance:
        problems.append(f"z against angle deviates from a line by {np.abs(residual).max():.3g} mm "
                        f"(tolerance {z_tolerance:g})")
    if problems:
        raise FocalSpotGeometryError("Not a uniform helix: " + "; ".join(problems))


def physical_coordinates(geometry: SimpleNamespace, offset, beta, row):
    """Physical detector coordinates hit by rays of the source-centred (virtual) detector.

    ``beta`` [rad] and ``row`` [mm] are coordinates on the cylinder of radius
    ``sdd + drho`` about the shifted source, in the frame of the sub-helix
    (rotated by dphi). Returned are the fan angle about the nominal focus and
    the height above the nominal focus on the physical cylinder of radius
    ``sdd``. ``beta`` and ``row`` broadcast.
    """
    dphi, dz, drho = (float(v) for v in offset)
    radius, distance = float(geometry.sod), float(geometry.sdd)
    beta = torch.as_tensor(beta, dtype=torch.float64)
    row = torch.as_tensor(row, dtype=torch.float64)
    source = ((radius + drho) * math.cos(dphi), (radius + drho) * math.sin(dphi))
    step_x, step_y = -(distance + drho) * torch.cos(beta - dphi), (distance + drho) * torch.sin(beta - dphi)
    off_x, off_y = source[0] - radius, source[1]
    a = (distance + drho) ** 2
    b = 2.0 * (off_x * step_x + off_y * step_y)
    c = off_x ** 2 + off_y ** 2 - distance ** 2
    t = (-b + torch.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)
    return torch.atan2(source[1] + t * step_y, radius - (source[0] + t * step_x)), -dz + t * row


def resampling_indices(geometry: SimpleNamespace, offset) -> tuple[torch.Tensor, torch.Tensor]:
    """Fractional physical (column, row) indices of every virtual detector pixel, each ``(rows, cols)``."""
    cols = torch.as_tensor(np.asarray(geometry.col_coords, dtype=np.float64))
    rows = torch.as_tensor(np.asarray(geometry.row_coords, dtype=np.float64))
    scale = (float(geometry.sdd) + float(offset[2])) / float(geometry.sdd)
    beta, height = physical_coordinates(geometry, offset, cols[None, :], scale * rows[:, None])
    col_index = (beta - cols[0]) * (cols.numel() - 1) / (cols[-1] - cols[0])
    row_index = (height - rows[0]) * (rows.numel() - 1) / (rows[-1] - rows[0])
    return col_index.expand_as(row_index), row_index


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


def sub_helix_geometry(geometry: SimpleNamespace, views: np.ndarray, offset) -> SimpleNamespace:
    """Geometry of the helix through ``views`` (every second view) with the source shifted by ``offset``.

    The sub-helix is written in the pipeline's own form (source height
    ``pitch * angle / 2 pi``), so its z offset moves the reconstruction grid
    instead of the source.
    """
    dphi, dz, drho = (float(v) for v in offset)
    pitch, delta = float(geometry.pitch_per_turn_orig), float(geometry.delta_s)
    source_pos = np.asarray(geometry.source_pos, dtype=np.float64)
    turn = pitch / (2.0 * math.pi)
    expected = (delta * np.arange(source_pos.size), turn * source_pos, turn * float(geometry.lambda_0))
    actual = (source_pos, np.asarray(geometry.gantry_movements, dtype=np.float64), float(geometry.gantry_begin_z))
    scale = max(1.0, abs(turn) * (abs(float(geometry.lambda_0)) + np.abs(source_pos).max()))
    if any(np.abs(np.asarray(e) - np.asarray(a)).max() > 1.0e-4 * scale for e, a in zip(expected, actual)):
        raise FocalSpotGeometryError("The geometry is not a uniformly sampled helix with z = pitch * angle / 2 pi")
    views = np.asarray(views)
    if views.size < 2 or (np.diff(views) != 2).any():
        raise FocalSpotGeometryError("A sub-helix consists of every second view")
    magnify = (float(geometry.sdd) + drho) / float(geometry.sdd)
    lambda_0 = float(geometry.lambda_0) + source_pos[views[0]] + dphi
    sub = SimpleNamespace(**vars(geometry))
    sub.sod = np.float32(float(geometry.sod) + drho)
    sub.sdd = np.float32(float(geometry.sdd) + drho)
    sub.delta_s = np.float32(2.0 * delta)
    sub.lambda_0 = np.float32(lambda_0)
    sub.source_pos = (2.0 * delta * np.arange(views.size)).astype(np.float32)
    sub.gantry_movements = (turn * 2.0 * delta * np.arange(views.size)).astype(np.float32)
    sub.gantry_begin_z = np.float32(turn * lambda_0)
    sub.total_projs = sub.angles_count = np.int32(views.size)
    if hasattr(geometry, "projections_per_2pi"):
        sub.projections_per_2pi = np.int32(int(geometry.projections_per_2pi) // 2)
    sub.detector_psize_w = np.float32(float(geometry.detector_psize_w) * magnify)
    sub.row_coords = (np.asarray(geometry.row_coords, dtype=np.float64) * magnify).astype(np.float32)
    sub.cf1_row_coords = (np.asarray(geometry.cf1_row_coords, dtype=np.float64) * magnify).astype(np.float32)
    if hasattr(geometry, "detector_rows"):
        det_h = float(geometry.detector_rows) * float(sub.detector_psize_w)
        if hasattr(geometry, "cone_beam_angle"):
            sub.cone_beam_angle = np.float32(math.atan((0.5 * det_h) / float(sub.sdd)))
        if hasattr(geometry, "pitch_factor") and det_h > 0.0:
            pf = pitch / det_h
            sub.pitch_factor = np.float32(pf)
            if hasattr(geometry, "pitch_factor_calibrated"):
                sub.pitch_factor_calibrated = np.float32(pf * float(sub.sdd) / float(sub.sod))
    sub.z_coord = (np.asarray(geometry.z_coord, dtype=np.float64) + dz + turn * dphi).astype(np.float32)
    return sub


def reconstruction_radius(geometry: SimpleNamespace) -> float:
    """Largest distance from the rotation axis inside the circular field of view of the image grid."""
    x = np.asarray(geometry.x_coord, dtype=np.float64)
    y = np.asarray(geometry.y_coord, dtype=np.float64)
    centre = math.hypot(0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max()))
    return centre + 0.5 * max(np.ptp(x) + abs(x[1] - x[0]), np.ptp(y) + abs(y[1] - y[0]))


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
