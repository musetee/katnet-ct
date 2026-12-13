"""Pure-NumPy two-helix flying-focal-spot geometry and ray-cylinder coordinate maps.

With a z flying focal spot the source alternates view by view between two
positions, so the even and odd views each lie on an exact sub-helix (same
pitch, shifted radius, axial offset, and start angle). This module contains the
pure-NumPy validation, exact 3-D ray-cylinder intersection, fractional
resampling indices, and sub-helix geometry construction, with zero PyTorch
dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from types import SimpleNamespace
from typing import Any

import numpy as np


class FocalSpotGeometryError(ValueError):
    """The scan does not meet an assumption of the two-helix reconstruction."""


def _geom_get(geometry: Any, key: str, *default: Any) -> Any:
    if isinstance(geometry, Mapping):
        if key in geometry:
            return geometry[key]
        if default:
            return default[0]
        raise KeyError(key)
    if default:
        return getattr(geometry, key, default[0])
    return getattr(geometry, key)


def _geom_has(geometry: Any, key: str) -> bool:
    if isinstance(geometry, Mapping):
        return key in geometry
    return hasattr(geometry, key)


def view_offsets(proj_parser, views: int, *, reverse_views: bool = False) -> np.ndarray:
    """``(views, 3)`` array of ``(dphi [rad], dz [mm], drho [mm])`` in view order."""
    columns = []
    for name in ("dangles", "dz", "drho"):
        values = np.asarray(getattr(proj_parser, name, np.zeros(views)), dtype=np.float64)
        if values.shape != (views,) or not np.isfinite(values).all():
            raise ValueError(f"FFS {name} must contain one finite shift per view")
        columns.append(values[::-1] if reverse_views else values)
    return np.stack(columns, axis=1)


def check_alternating_offsets(
    offsets: np.ndarray,
    *,
    position_tolerance: float = 1.0e-4,
    dphi_tolerance: float = 1.0e-5,
) -> None:
    """Require two ``(dz, drho)`` pairs alternating with period 2 and nearly constant ``dphi``."""
    offsets = np.asarray(offsets, dtype=np.float64)
    if offsets.ndim != 2 or offsets.shape[1] != 3 or offsets.shape[0] < 4:
        raise FocalSpotGeometryError("offsets must have shape (views >= 4, 3)")
    problems = []
    for parity in (0, 1):
        spread = np.ptp(offsets[parity::2, 1:], axis=0)
        if (spread > position_tolerance).any():
            problems.append(
                f"(dz, drho) of the {'even' if parity == 0 else 'odd'} views vary by "
                f"{spread[0]:.3g}, {spread[1]:.3g} mm (tolerance {position_tolerance:g})"
            )
    step = np.abs(np.median(offsets[0::2, 1:], axis=0) - np.median(offsets[1::2, 1:], axis=0))
    if (step <= position_tolerance).all():
        problems.append("even and odd views have the same (dz, drho): no alternating focal spot")
    if np.ptp(offsets[:, 0]) >= dphi_tolerance:
        problems.append(f"dphi varies by {np.ptp(offsets[:, 0]):.3g} rad (tolerance {dphi_tolerance:g})")
    if problems:
        raise FocalSpotGeometryError("Not a two-position flying focal spot: " + "; ".join(problems))


def check_uniform_helix(
    angles: np.ndarray,
    z_positions: np.ndarray,
    *,
    angle_tolerance: float = 1.0e-6,
    z_tolerance: float = 0.1,
) -> None:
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
        problems.append(
            f"z against angle deviates from a line by {np.abs(residual).max():.3g} mm "
            f"(tolerance {z_tolerance:g})"
        )
    if problems:
        raise FocalSpotGeometryError("Not a uniform helix: " + "; ".join(problems))


def physical_coordinates_np(geometry: Any, offset, beta, row) -> tuple[np.ndarray, np.ndarray]:
    """Physical detector coordinates hit by rays of the source-centred virtual detector.

    ``beta`` [rad] and ``row`` [mm] are coordinates on the cylinder of radius
    ``sdd + drho`` about the shifted source, in the frame of the sub-helix
    (rotated by ``dphi``). Returned are the fan angle about the nominal focus
    and the height above the nominal focus on the physical cylinder of radius
    ``sdd``. ``beta`` and ``row`` broadcast under standard NumPy rules.
    """
    dphi, dz, drho = (float(v) for v in offset)
    radius = float(_geom_get(geometry, "sod"))
    distance = float(_geom_get(geometry, "sdd"))
    beta_arr = np.asarray(beta, dtype=np.float64)
    row_arr = np.asarray(row, dtype=np.float64)
    source_x = (radius + drho) * math.cos(dphi)
    source_y = (radius + drho) * math.sin(dphi)
    step_x = -(distance + drho) * np.cos(beta_arr - dphi)
    step_y = (distance + drho) * np.sin(beta_arr - dphi)
    off_x, off_y = source_x - radius, source_y
    a = (distance + drho) ** 2
    b = 2.0 * (off_x * step_x + off_y * step_y)
    c = off_x ** 2 + off_y ** 2 - distance ** 2
    t = (-b + np.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)
    alpha_phys = np.arctan2(source_y + t * step_y, radius - (source_x + t * step_x))
    w_phys = -dz + t * row_arr
    return np.asarray(alpha_phys, dtype=np.float64), np.asarray(w_phys, dtype=np.float64)


def resampling_indices_np(geometry: Any, offset) -> tuple[np.ndarray, np.ndarray]:
    """Fractional physical ``(column, row)`` indices of every virtual detector pixel, each ``(rows, cols)``."""
    cols = np.asarray(_geom_get(geometry, "col_coords"), dtype=np.float64)
    rows = np.asarray(_geom_get(geometry, "row_coords"), dtype=np.float64)
    sdd = float(_geom_get(geometry, "sdd"))
    scale = (sdd + float(offset[2])) / sdd
    beta, height = physical_coordinates_np(geometry, offset, cols[None, :], scale * rows[:, None])
    col_index = (beta - cols[0]) * (cols.size - 1) / (cols[-1] - cols[0])
    row_index = (height - rows[0]) * (rows.size - 1) / (rows[-1] - rows[0])
    return (
        np.ascontiguousarray(np.broadcast_to(col_index, row_index.shape), dtype=np.float64),
        np.ascontiguousarray(row_index, dtype=np.float64),
    )


def sub_helix_geometry(geometry: Any, views: np.ndarray, offset) -> SimpleNamespace:
    """Geometry of the helix through ``views`` (every second view) with the source shifted by ``offset``.

    The sub-helix is written in the pipeline's canonical form (source height
    ``pitch * angle / (2 * pi)``), so its axial offset shifts the reconstruction
    grid instead of the source.
    """
    dphi, dz, drho = (float(v) for v in offset)
    pitch = float(_geom_get(geometry, "pitch_per_turn_orig"))
    delta = float(_geom_get(geometry, "delta_s"))
    source_pos = np.asarray(_geom_get(geometry, "source_pos"), dtype=np.float64)
    gantry_movements = np.asarray(_geom_get(geometry, "gantry_movements"), dtype=np.float64)
    lambda_0_orig = float(_geom_get(geometry, "lambda_0"))
    gantry_begin_z = float(_geom_get(geometry, "gantry_begin_z"))

    turn = pitch / (2.0 * math.pi)
    expected = (delta * np.arange(source_pos.size), turn * source_pos, turn * lambda_0_orig)
    actual = (source_pos, gantry_movements, gantry_begin_z)
    scale = max(1.0, abs(turn) * (abs(lambda_0_orig) + float(np.abs(source_pos).max())))
    if any(np.abs(np.asarray(e) - np.asarray(a)).max() > 1.0e-4 * scale for e, a in zip(expected, actual)):
        raise FocalSpotGeometryError("The geometry is not a uniformly sampled helix with z = pitch * angle / 2 pi")
    views = np.asarray(views)
    if views.size < 2 or (np.diff(views) != 2).any():
        raise FocalSpotGeometryError("A sub-helix consists of every second view")

    sod = float(_geom_get(geometry, "sod"))
    sdd = float(_geom_get(geometry, "sdd"))
    magnify = (sdd + drho) / sdd
    lambda_0 = lambda_0_orig + float(source_pos[views[0]]) + dphi

    base_dict = dict(geometry) if isinstance(geometry, Mapping) else dict(vars(geometry))
    sub = SimpleNamespace(**base_dict)
    sub.sod = np.float32(sod + drho)
    sub.sdd = np.float32(sdd + drho)
    sub.delta_s = np.float32(2.0 * delta)
    sub.lambda_0 = np.float32(lambda_0)
    sub.source_pos = (2.0 * delta * np.arange(views.size)).astype(np.float32)
    sub.gantry_movements = (turn * 2.0 * delta * np.arange(views.size)).astype(np.float32)
    sub.gantry_begin_z = np.float32(turn * lambda_0)
    sub.total_projs = sub.angles_count = np.int32(views.size)
    if _geom_has(geometry, "projections_per_2pi"):
        sub.projections_per_2pi = np.int32(int(_geom_get(geometry, "projections_per_2pi")) // 2)
    sub.detector_psize_w = np.float32(float(_geom_get(geometry, "detector_psize_w")) * magnify)
    sub.row_coords = (np.asarray(_geom_get(geometry, "row_coords"), dtype=np.float64) * magnify).astype(np.float32)
    sub.cf1_row_coords = (np.asarray(_geom_get(geometry, "cf1_row_coords"), dtype=np.float64) * magnify).astype(np.float32)
    if _geom_has(geometry, "detector_rows"):
        det_h = float(_geom_get(geometry, "detector_rows")) * float(sub.detector_psize_w)
        if _geom_has(geometry, "cone_beam_angle"):
            sub.cone_beam_angle = np.float32(math.atan((0.5 * det_h) / float(sub.sdd)))
        if _geom_has(geometry, "pitch_factor") and det_h > 0.0:
            pf = pitch / det_h
            sub.pitch_factor = np.float32(pf)
            if _geom_has(geometry, "pitch_factor_calibrated"):
                sub.pitch_factor_calibrated = np.float32(pf * float(sub.sdd) / float(sub.sod))
    sub.z_coord = (np.asarray(_geom_get(geometry, "z_coord"), dtype=np.float64) + dz + turn * dphi).astype(np.float32)
    return sub


def reconstruction_radius(geometry: Any) -> float:
    """Largest distance from the rotation axis inside the circular field of view of the image grid."""
    x = np.asarray(_geom_get(geometry, "x_coord"), dtype=np.float64)
    y = np.asarray(_geom_get(geometry, "y_coord"), dtype=np.float64)
    centre = math.hypot(0.5 * (float(x.min()) + float(x.max())), 0.5 * (float(y.min()) + float(y.max())))
    return centre + 0.5 * max(
        float(np.ptp(x)) + abs(float(x[1] - x[0])),
        float(np.ptp(y)) + abs(float(y[1] - y[0])),
    )


__all__ = [
    "FocalSpotGeometryError",
    "check_alternating_offsets",
    "check_uniform_helix",
    "physical_coordinates_np",
    "reconstruction_radius",
    "resampling_indices_np",
    "sub_helix_geometry",
    "view_offsets",
]
