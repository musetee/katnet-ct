"""Pure-NumPy 3-D per-view vector geometry adapter and padded solver lattice.

Converts canonical helical DICOM-CT-PD geometry into per-view 3-D vectors
``(source, detector, u_axis, v_axis)``, computes the padded cubic solver grid
covering the detector FOV and helical cone envelope, and exports arrays for
``diffct``, ASTRA ``cone_vec``, and TIGRE with zero PyTorch dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
import math
from types import SimpleNamespace
from typing import Any
import warnings

import numpy as np

logger = logging.getLogger(__name__)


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


def shifted_source_np(radius, angle, z, dphi, dz, drho) -> np.ndarray:
    """Source-only flying focal spot displacement in cylindrical coordinates.

    Returns a ``float64`` array with trailing axis ``(x, y, z)`` (shape ``(N, 3)``
    for 1-D per-view arrays).
    """
    r = np.asarray(radius, dtype=np.float64) + np.asarray(drho, dtype=np.float64)
    phi = np.asarray(angle, dtype=np.float64) + np.asarray(dphi, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64) + np.asarray(dz, dtype=np.float64)
    r, phi, z_arr = np.broadcast_arrays(r, phi, z_arr)
    return np.stack((r * np.cos(phi), r * np.sin(phi), z_arr), axis=-1)


def _center_and_step(coordinates: np.ndarray, fallback_step: float, name: str) -> tuple[float, float]:
    """Centre and median step of detector coordinates; warns when they are not uniform."""
    coordinates = np.asarray(coordinates, dtype=np.float64)
    center_index = 0.5 * (coordinates.size - 1)
    center = float(np.interp(center_index, np.arange(coordinates.size), coordinates))
    if coordinates.size == 1:
        return center, float(fallback_step)
    differences = np.diff(coordinates)
    step = float(np.median(differences))
    if step == 0.0 or not np.isfinite(step):
        raise ValueError(f"{name} coordinates have an invalid detector step")
    maximum_deviation = float(np.max(np.abs(differences - step)))
    if maximum_deviation > max(1.0e-6, abs(step) * 1.0e-3):
        logger.warning(
            "%s detector coordinates are not uniform; the projector uses "
            "their median step %.8g (maximum deviation %.8g)",
            name,
            step,
            maximum_deviation,
        )
    return center, step


def reconstruction_voxel_spacing_mm(geometry: Any) -> tuple[float, float, float]:
    """Calculate positive ``(z, y, x)`` spacing from reconstruction coordinates."""

    def coordinate_spacing(
        coordinates: np.ndarray,
        fallback_spacing: float,
        name: str,
    ) -> float:
        coordinates = np.asarray(coordinates, dtype=np.float64)
        if coordinates.size == 0 or not np.isfinite(coordinates).all():
            raise ValueError(f"{name} coordinates must be finite and non-empty")
        if coordinates.size == 1:
            spacing = abs(float(fallback_spacing))
        else:
            differences = np.abs(np.diff(coordinates))
            spacing = float(np.median(differences))
            if not np.allclose(differences, spacing, rtol=1.0e-4, atol=1.0e-6):
                raise ValueError(f"{name} coordinates must be uniformly spaced")
        if spacing <= 0.0 or not np.isfinite(spacing):
            raise ValueError(f"{name} spacing must be finite and positive")
        return spacing

    spacing_x = coordinate_spacing(
        _geom_get(geometry, "x_coord"),
        _geom_get(geometry, "phantom_voxel_size_xy"),
        "X",
    )
    spacing_y = coordinate_spacing(
        _geom_get(geometry, "y_coord"),
        _geom_get(geometry, "phantom_voxel_size_xy"),
        "Y",
    )
    spacing_z = coordinate_spacing(
        _geom_get(geometry, "z_coord"),
        _geom_get(geometry, "phantom_voxel_size_z"),
        "Z",
    )
    return spacing_z, spacing_y, spacing_x


def solver_grid(geometry: Any, *, padded: bool = True) -> SimpleNamespace:
    """Cubic solver lattice covering the image, optionally the detector FOV and helix cone."""
    spacing_z, spacing_y, step = reconstruction_voxel_spacing_mm(geometry)
    if not math.isclose(step, spacing_y, rel_tol=1.0e-4):
        raise ValueError(f"In-plane spacings differ ({spacing_y}, {step}); cubic voxels need equal x/y spacing")
    sod = float(_geom_get(geometry, "sod"))
    sdd = float(_geom_get(geometry, "sdd"))
    beta = np.asarray(_geom_get(geometry, "col_coords"), dtype=np.float64)
    rows = np.asarray(_geom_get(geometry, "row_coords"), dtype=np.float64)
    half_column = 0.5 * float(np.abs(np.diff(beta)).max(initial=0.0))
    half_row = 0.5 * float(np.abs(np.diff(rows)).max(initial=0.0))
    raw_mode = _geom_get(geometry, "detector_mode", "curve")
    detector_mode = "curve" if raw_mode is None else str(raw_mode)
    if detector_mode == "flat":
        alpha_max = math.atan((float(np.abs(beta).max()) + half_column) / sdd)
    else:
        alpha_max = min(0.5 * math.pi - 1.0e-6, float(np.abs(beta).max()) + half_column)
    radius = sod * math.sin(alpha_max)

    def padding(low: float, high: float, target_low: float, target_high: float) -> tuple[int, int]:
        if not padded:
            return 0, 0
        return (
            max(0, math.ceil((low - target_low) / step - 1.0e-6)),
            max(0, math.ceil((target_high - high) / step - 1.0e-6)),
        )

    axes = {}
    for name in ("x", "y"):
        coords = np.asarray(_geom_get(geometry, f"{name}_coord"), dtype=np.float64)
        low, high = float(coords.min()) - 0.5 * step, float(coords.max()) + 0.5 * step
        before, after = padding(low, high, -radius, radius)
        axes[name] = (low - before * step, before, coords.size, before + coords.size + after)

    # Exact transverse distance envelope from the source circle (radius sod) to
    # any point in the padded rectangular in-plane grid [x_lo, x_hi] x [y_lo, y_hi]:
    # for both curved cylindrical (radius sdd about source) and flat (distance sdd)
    # detectors, the supremum over all gantry angles lambda in [0, 2*pi) is
    # achieved along the diagonal ray (alpha = 0) to the farthest grid corner at
    # radius r_corner = hypot(x_max_abs, y_max_abs), giving (sod + r_corner) / sdd.
    x_lo, x_hi = axes["x"][0], axes["x"][0] + axes["x"][3] * step
    y_lo, y_hi = axes["y"][0], axes["y"][0] + axes["y"][3] * step
    r_corner = max(radius, math.hypot(max(abs(x_lo), abs(x_hi)), max(abs(y_lo), abs(y_hi))))
    source_z = np.asarray(_geom_get(geometry, "gantry_movements"), dtype=np.float64) + float(
        _geom_get(geometry, "gantry_begin_z")
    )
    inner_reach = max(0.0, sod - r_corner) / sdd
    outer_reach = (sod + r_corner) / sdd
    w_low = float(rows.min() - half_row)
    w_high = float(rows.max() + half_row)
    ray_low = float(source_z.min() + min(w_low * inner_reach, w_low * outer_reach))
    ray_high = float(source_z.max() + max(w_high * inner_reach, w_high * outer_reach))
    z_coord = np.asarray(_geom_get(geometry, "z_coord"), dtype=np.float64)
    image_low = float(z_coord.min()) - 0.5 * spacing_z
    image_depth = int(math.ceil((float(z_coord.max()) + 0.5 * spacing_z - image_low) / step - 1.0e-6))
    before, after = padding(image_low, image_low + image_depth * step, ray_low, ray_high)
    z_start = image_low - before * step
    depth = before + image_depth + after
    (x_start, x_before, nx, width), (y_start, y_before, ny, height) = axes["x"], axes["y"]
    center_z = z_start + 0.5 * depth * step if padded else 0.5 * (float(z_coord.min()) + float(z_coord.max()))
    return SimpleNamespace(
        step=step,
        shape=(depth, height, width),
        center=np.array([x_start + 0.5 * width * step, y_start + 0.5 * height * step, center_z]),
        z_start=z_start,
        image_y=slice(y_before, y_before + ny),
        image_x=slice(x_before, x_before + nx),
        field_of_view_radius=radius,
        padding_zyx=[[before, after], [y_before, height - y_before - ny], [x_before, width - x_before - nx]],
    )


def _normalize_voxel_size(voxel_size: float | Sequence[float]) -> np.ndarray:
    arr = np.asarray(voxel_size, dtype=np.float64)
    if arr.ndim == 0:
        val = float(arr)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"voxel_size must be positive and finite, got {voxel_size!r}")
        return np.array([val, val, val], dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"voxel_size must be a positive scalar or (vx, vy, vz) triple, got {voxel_size!r}")
    return arr


@dataclass(frozen=True)
class VectorGeometry:
    """Per-view 3-D cone-beam vector geometry in the volume-centred world frame.

    Attributes
    ----------
    source, detector, u_axis, v_axis : np.ndarray
        ``(N, 3)`` ``float64`` per-view source position, detector centre,
        unit column-step direction, and unit row-step direction in millimetres,
        shifted so that ``volume_center`` sits at the origin.
    detector_shape : tuple[int, int]
        ``(cols, rows)`` matching the ``(U, V)`` convention.
    detector_spacing : tuple[float, float]
        ``(du_arc_mm, dv_mm)`` detector pixel pitches in millimetres.
    detector_mode : str
        ``"curve"`` (cylindrical arc about the nominal source) or ``"flat"``.
    bend_sign : float
        ``+1.0`` or ``-1.0`` orienting the local cylindrical surface normal
        ``cross(u_axis, v_axis)`` toward the source.
    sdd : float
        Source-to-detector distance in millimetres.
    ffs_applied : bool
        ``True`` if non-zero per-view flying-focal-spot source displacements
        were applied.
    """

    source: np.ndarray
    detector: np.ndarray
    u_axis: np.ndarray
    v_axis: np.ndarray
    detector_shape: tuple[int, int]
    detector_spacing: tuple[float, float]
    detector_mode: str
    bend_sign: float
    sdd: float
    ffs_applied: bool
    sod: float = 0.0
    source_angles: np.ndarray | None = None
    source_z: np.ndarray | None = None
    volume_center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    detector_offset_uv: tuple[float, float] = (0.0, 0.0)

    def to_diffct_arrays(
        self,
        *,
        dtype: Any = np.float32,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(source, detector, u_axis, v_axis)`` contiguous arrays for ``diffct``."""
        return (
            np.ascontiguousarray(self.source, dtype=dtype),
            np.ascontiguousarray(self.detector, dtype=dtype),
            np.ascontiguousarray(self.u_axis, dtype=dtype),
            np.ascontiguousarray(self.v_axis, dtype=dtype),
        )

    def to_astra_cone_vec(self, voxel_size: float | Sequence[float] = 1.0) -> np.ndarray:
        """Return an ``(N, 12)`` ASTRA ``cone_vec`` matrix in voxel units.

        Columns are ``[srcX, srcY, srcZ, dX, dY, dZ, uX, uY, uZ, vX, vY, vZ]``
        where ``u`` and ``v`` carry the physical detector pitches ``(du, dv)``
        divided by ``voxel_size``. Emits a ``UserWarning`` when
        ``detector_mode == "curve"`` because ASTRA ``cone_vec`` models flat
        detector panels only (tangent-plane approximation at ``alpha = 0``).
        """
        if self.detector_mode == "curve":
            warnings.warn(
                "ASTRA cone_vec assumes a flat detector panel; curved cylindrical "
                "detector geometry is exported using its tangent plane at alpha = 0.",
                UserWarning,
                stacklevel=2,
            )
        vs = _normalize_voxel_size(voxel_size)
        du_mm, dv_mm = self.detector_spacing
        src = self.source / vs
        det = self.detector / vs
        u_vec = (self.u_axis * float(du_mm)) / vs
        v_vec = (self.v_axis * float(dv_mm)) / vs
        return np.ascontiguousarray(np.concatenate((src, det, u_vec, v_vec), axis=1), dtype=np.float64)

    def to_tigre_params(self) -> dict[str, Any]:
        """Return a pure-NumPy dictionary of TIGRE cone-beam geometry parameters.

        Keys follow TIGRE's ``Geometry`` naming (``DSD``, ``DSO``, ``nDetector``,
        ``dDetector``, ``sDetector``, ``angles``, ``offOrigin``, ``offDetector``,
        ``mode``). Emits a ``UserWarning`` when ``detector_mode == "curve"`` or
        ``ffs_applied`` is ``True``, since standard TIGRE assumes flat panels
        and nominal source trajectories without per-view focal-spot shifts.
        """
        if self.detector_mode == "curve" or self.ffs_applied:
            reasons = []
            if self.detector_mode == "curve":
                reasons.append("curved cylindrical detector approximated as flat")
            if self.ffs_applied:
                reasons.append("per-view flying-focal-spot shifts are not represented in nominal TIGRE angles/DSO")
            warnings.warn(
                "TIGRE geometry export approximation: " + "; ".join(reasons) + ".",
                UserWarning,
                stacklevel=2,
            )
        cx, cy, cz = (float(c) for c in self.volume_center)
        if self.source_angles is not None:
            angles = np.asarray(self.source_angles, dtype=np.float64)
        else:
            angles = np.arctan2(self.source[:, 1] + cy, self.source[:, 0] + cx)
        if self.source_z is not None:
            z_src = np.asarray(self.source_z, dtype=np.float64)
        else:
            z_src = self.source[:, 2] + cz
        sod = float(self.sod)
        if sod <= 0.0:
            sod = float(np.median(np.hypot(self.source[:, 0] + cx, self.source[:, 1] + cy)))
        cols, rows = int(self.detector_shape[0]), int(self.detector_shape[1])
        du_mm, dv_mm = float(self.detector_spacing[0]), float(self.detector_spacing[1])
        u_off, v_off = float(self.detector_offset_uv[0]), float(self.detector_offset_uv[1])
        off_origin = np.column_stack(
            (
                np.full(angles.size, cx, dtype=np.float64),
                np.full(angles.size, cy, dtype=np.float64),
                cz - z_src,
            )
        )
        return {
            "DSD": float(self.sdd),
            "DSO": sod,
            "nDetector": np.array([rows, cols], dtype=np.int64),
            "dDetector": np.array([dv_mm, du_mm], dtype=np.float64),
            "sDetector": np.array([rows * dv_mm, cols * du_mm], dtype=np.float64),
            "angles": np.ascontiguousarray(angles, dtype=np.float64),
            "offOrigin": np.ascontiguousarray(off_origin, dtype=np.float64),
            "offDetector": np.array([v_off, u_off], dtype=np.float64),
            "mode": "cone",
            "detector_mode": self.detector_mode,
            "ffs_applied": self.ffs_applied,
        }


def build_vector_geometry(
    geometry: Any,
    proj_parser: Any = None,
    *,
    volume_center: Sequence[float] = (0.0, 0.0, 0.0),
    apply_ffs: bool = True,
) -> VectorGeometry:
    """Build per-view 3-D vector geometry from canonical helical CT metadata.

    Parameters
    ----------
    geometry : dict or SimpleNamespace
        Canonical geometry produced by :func:`dicom_ct_pd.build_geometry_dict`
        (or an equivalent namespace).
    proj_parser : DicomParser or SimpleNamespace, optional
        Supplies singleton-axis detector-pitch fallbacks (``du``, ``dv``) and
        per-view flying-focal-spot shifts (``dangles``, ``dz``, ``drho``).
    volume_center : sequence of 3 floats, default ``(0.0, 0.0, 0.0)``
        World-frame ``(x, y, z)`` centre subtracted from source and detector
        coordinates so the volume is centred at the origin.
    apply_ffs : bool, default ``True``
        Apply per-view flying-focal-spot shifts to the source while keeping the
        detector fixed (negating DICOM ``dz`` to match the canonical world z
        axis).
    """
    sod = float(_geom_get(geometry, "sod"))
    sdd = float(_geom_get(geometry, "sdd"))
    detector_rows = int(_geom_get(geometry, "detector_rows"))
    detector_cols = int(_geom_get(geometry, "detector_cols"))
    col_coords = np.asarray(_geom_get(geometry, "col_coords"), dtype=np.float64)
    row_coords = np.asarray(_geom_get(geometry, "row_coords"), dtype=np.float64)
    if col_coords.shape != (detector_cols,):
        raise ValueError(f"geometry.col_coords has shape {col_coords.shape}; expected ({detector_cols},)")
    if row_coords.shape != (detector_rows,):
        raise ValueError(f"geometry.row_coords has shape {row_coords.shape}; expected ({detector_rows},)")

    raw_mode = _geom_get(geometry, "detector_mode", "curve")
    detector_mode = "curve" if raw_mode is None else str(raw_mode)
    if proj_parser is not None and hasattr(proj_parser, "du"):
        col_fallback = float(proj_parser.du) if detector_mode == "flat" else float(proj_parser.du) / sdd
    else:
        col_fallback = float(_geom_get(geometry, "detector_psize_u", 0.0))
    if proj_parser is not None and hasattr(proj_parser, "dv"):
        row_fallback = float(proj_parser.dv)
    else:
        row_fallback = float(_geom_get(geometry, "detector_psize_w", 0.0))

    col_center, col_step = _center_and_step(col_coords, col_fallback, "Column")
    row_center_mm, row_step_mm = _center_and_step(row_coords, row_fallback, "Row")

    angles = np.asarray(_geom_get(geometry, "source_pos"), dtype=np.float64) + float(_geom_get(geometry, "lambda_0"))
    z_shift = np.asarray(_geom_get(geometry, "gantry_movements"), dtype=np.float64) + float(
        _geom_get(geometry, "gantry_begin_z")
    )
    if angles.shape != z_shift.shape:
        raise ValueError("Source angle and z-position arrays must have equal length")

    center = np.asarray(volume_center, dtype=np.float64)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError(f"volume_center must contain 3 finite coordinates, got {volume_center!r}")

    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    zero = np.zeros_like(angles)

    source = np.stack((sod * cos_a, sod * sin_a, z_shift), axis=1) - center
    inward = np.stack((-cos_a, -sin_a, zero), axis=1)
    tangent = np.stack((-sin_a, cos_a, zero), axis=1)

    if detector_mode == "flat":
        center_ray = inward
        detector = source + sdd * inward + col_center * tangent
        detector[:, 2] += row_center_mm
        u_axis = tangent * math.copysign(1.0, col_step)
        du_arc_mm = abs(col_step)
        u_center_mm = col_center
    else:
        beta_center = col_center
        beta_step = col_step
        center_ray = inward * math.cos(beta_center) + tangent * math.sin(beta_center)
        detector = source + sdd * center_ray
        detector[:, 2] += row_center_mm
        column_tangent = -inward * math.sin(beta_center) + tangent * math.cos(beta_center)
        u_axis = column_tangent * math.copysign(1.0, beta_step)
        du_arc_mm = abs(beta_step) * sdd
        u_center_mm = sdd * beta_center

    v_axis = np.stack((zero, zero, np.full_like(angles, math.copysign(1.0, row_step_mm))), axis=1)

    n_views = angles.size
    shifts: list[np.ndarray] = []
    reverse_ffs = bool(_geom_get(geometry, "ffs_reverse_views", False))
    for name in ("dangles", "dz", "drho"):
        if proj_parser is not None:
            values = np.asarray(getattr(proj_parser, name, np.zeros(n_views)), dtype=np.float64)
        else:
            values = np.zeros(n_views, dtype=np.float64)
        if values.shape != (n_views,) or not np.isfinite(values).all():
            raise ValueError(f"FFS {name} must contain one finite shift per view")
        if reverse_ffs:
            values = values[::-1].copy()
        shifts.append(values)

    has_nonzero_ffs = any(bool(np.any(s != 0.0)) for s in shifts)
    ffs_applied = bool(apply_ffs and has_nonzero_ffs)
    logger.info(
        "FFS %s: dphi [%.8g, %.8g] rad, dz [%.8g, %.8g] mm, drho [%.8g, %.8g] mm",
        "applied" if ffs_applied else "not applied",
        *(float(v) for s in shifts for v in (s.min(), s.max())),
    )
    if ffs_applied:
        # Canonical reconstruction world reverses the DICOM axial direction.
        source = shifted_source_np(sod, angles, z_shift, shifts[0], -shifts[1], shifts[2]) - center

    toward_source = float(np.dot(np.cross(u_axis[0], v_axis[0]), -center_ray[0]))
    bend_sign = float(math.copysign(1.0, toward_source))

    return VectorGeometry(
        source=np.ascontiguousarray(source, dtype=np.float64),
        detector=np.ascontiguousarray(detector, dtype=np.float64),
        u_axis=np.ascontiguousarray(u_axis, dtype=np.float64),
        v_axis=np.ascontiguousarray(v_axis, dtype=np.float64),
        detector_shape=(detector_cols, detector_rows),
        detector_spacing=(float(du_arc_mm), float(abs(row_step_mm))),
        detector_mode=detector_mode,
        bend_sign=bend_sign,
        sdd=sdd,
        ffs_applied=ffs_applied,
        sod=sod,
        source_angles=np.ascontiguousarray(angles, dtype=np.float64),
        source_z=np.ascontiguousarray(z_shift, dtype=np.float64),
        volume_center=(float(center[0]), float(center[1]), float(center[2])),
        detector_offset_uv=(float(u_center_mm), float(row_center_mm)),
    )


__all__ = [
    "VectorGeometry",
    "_center_and_step",
    "build_vector_geometry",
    "reconstruction_voxel_spacing_mm",
    "shifted_source_np",
    "solver_grid",
]
