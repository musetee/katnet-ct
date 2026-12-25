"""Per-view cone-beam trajectory and detector-surface helpers for Katsevich reconstruction.

The Katsevich implementation is defined on a helix: a constant source radius
``sod``, a constant source-to-detector distance ``sdd``, a constant angular
step ``delta_s`` and a uniform detector grid in fan angle (``"curve"``,
cylindrical detector about the source) or lateral millimetres (``"flat"``).
This module derives those quantities from a per-view cone trajectory
``(src_pos, det_center, det_u_vec, det_v_vec)`` and an optional
``detector_surface`` callback, and builds such trajectories from scanner
parameters.

This trajectory and detector-surface interface is an independent Katsevich
implementation API-compatible with ``diffct`` v2 trajectory and
detector-surface conventions (duck-typed tuples and callables; ``diffct`` is
not required as a dependency), not derived from ``diffct``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class HelixGeometry:
    """Internal single-helix geometry derived from a v2 trajectory.

    ``view_angles`` are the unwrapped source azimuths ``lambda_0 + k*delta_s``
    of the stored views; ``col_coords``/``row_coords`` are the detector sample
    coordinates the reconstruction uses (fan angles in radians for
    ``detector_mode="curve"``, lateral and axial millimetres for ``"flat"``).
    ``flip_u``/``flip_v`` record the sinogram-axis canonicalization applied to
    reach increasing coordinates.
    """

    view_angles: torch.Tensor
    source_z: torch.Tensor
    lambda_0: float
    delta_s: float
    sod: float
    sdd: float
    pitch_per_turn: float
    z_offset: float | torch.Tensor
    detector_mode: str
    detector_cols: int
    detector_rows: int
    detector_psize_u: float
    detector_psize_w: float
    col_coords: torch.Tensor
    row_coords: torch.Tensor
    flip_u: bool = False
    flip_v: bool = False


def _is_parameterized(surface) -> bool:
    """Duck-typed diffct ``ParameterizedSurface`` (sampler + parameters)."""
    return (
        hasattr(surface, "sampler")
        and hasattr(surface, "parameters")
        and callable(getattr(surface, "sampler"))
    )


def _detector_grids(detector_shape, spacing):
    """Centred physical float64 pixel grids, diffct's convention."""
    axes = [
        (torch.arange(size, dtype=torch.float64) + 0.5 - size / 2) * pitch
        for size, pitch in zip(detector_shape, spacing)
    ]
    return torch.meshgrid(*axes, indexing="ij")


def _surface_offsets(detector_surface, detector_shape, detector_spacing, n_views):
    """Sample ``detector_surface`` into shared ``(U, V, 3)`` local offsets.

    Plain callables receive the centred ``(u, v)`` grids like diffct's
    projector; parameterized surfaces additionally receive the global view
    indices. Per-view results must agree across views (a single-helix
    Katsevich reconstruction has one detector grid).
    """
    u, v = _detector_grids(detector_shape, detector_spacing)
    if _is_parameterized(detector_surface):
        ids = torch.arange(n_views, dtype=torch.int64)
        offsets = detector_surface.sampler(
            u, v, ids, *detector_surface.parameters
        )
    elif callable(detector_surface):
        offsets = detector_surface(u, v)
    else:
        raise TypeError("detector_surface must be callable or a ParameterizedSurface")
    if not isinstance(offsets, torch.Tensor) or not torch.is_floating_point(offsets):
        raise TypeError("detector_surface must return a floating-point tensor")
    shared = (*detector_shape, 3)
    if tuple(offsets.shape) == (n_views, *shared):
        if not torch.allclose(
            offsets, offsets[:1].expand_as(offsets), rtol=1e-5, atol=1e-6
        ):
            raise ValueError(
                "katsevich() needs one shared detector grid; the surface returns "
                "per-view offsets (a two-helix variant handles that case)"
            )
        offsets = offsets[0]
    if tuple(offsets.shape) != shared:
        raise ValueError(
            f"detector_surface must return {shared} or {(n_views, *shared)}, "
            f"got {tuple(offsets.shape)}"
        )
    return offsets.detach().to(device="cpu", dtype=torch.float64)


def _uniform_axis(values, name, rtol=2e-4, atol=1e-5):
    """Collapse a ``(..., samples)`` coordinate table to one increasing axis."""
    flat = values.reshape(-1, values.shape[-1])
    profile = flat.mean(dim=0)
    spread = (flat - profile).abs().max()
    scale = max(1.0, float(profile.abs().max()))
    if float(spread) > atol + rtol * scale:
        raise ValueError(f"{name} coordinates are not uniform across the detector")
    steps = profile[1:] - profile[:-1]
    step = float(steps.mean())
    if not torch.allclose(steps, torch.full_like(steps, step), rtol=rtol, atol=atol):
        raise ValueError(f"{name} coordinates are not uniformly sampled")
    return profile, step


def extract_helix_geometry(
    trajectory,
    detector_shape,
    *,
    detector_spacing=1.0,
    detector_surface=None,
    detector="auto",
    angles=None,
    pitch=None,
) -> HelixGeometry:
    """Derive the single-helix Katsevich geometry from a v2 cone trajectory.

    ``trajectory`` is ``(src_pos, det_center, det_u_vec, det_v_vec)``, each
    ``(views, 3)``. ``detector_shape`` is ``(U, V)`` (channels, rows) and
    ``detector_spacing`` the physical ``(du, dv)`` pixel pitch. ``angles``
    optionally supplies the unwrapped source azimuths; otherwise they are
    recovered from ``src_pos`` and unwrapped. ``pitch`` (signed table feed per
    turn) defaults to a least-squares fit of source z against angle.

    The detector sample grid comes from ``detector_surface`` when given (a
    ``surface(u, v) -> (u', v', n')`` callback in diffct's local-offset
    convention, or a ``ParameterizedSurface``); with ``detector_surface=None``
    an ideal cylindrical detector about each source is assumed for
    ``detector="curve"`` and a flat panel for ``detector="flat"``.
    ``detector="auto"`` detects the cylinder from the sampled pixel distances.
    """
    if len(trajectory) != 4:
        raise ValueError("trajectory must be (src_pos, det_center, det_u_vec, det_v_vec)")
    src, det_center, det_u, det_v = (
        t.detach().to(device="cpu", dtype=torch.float64) for t in trajectory
    )
    n_views = int(src.shape[0])
    if src.shape != (n_views, 3) or det_center.shape != src.shape \
            or det_u.shape != src.shape or det_v.shape != src.shape:
        raise ValueError("every trajectory component must have shape (views, 3)")
    if not all(torch.isfinite(t).all() for t in (src, det_center, det_u, det_v)):
        raise ValueError("trajectory must be finite")
    U, V = (int(s) for s in detector_shape)
    if isinstance(detector_spacing, (int, float)):
        du = dv = float(detector_spacing)
    else:
        du, dv = (float(s) for s in detector_spacing)

    # ---- helix parameters -------------------------------------------------
    # FFS-offset views wobble the measured radius/distance by millimetres;
    # tolerances accept that while still rejecting a wrong trajectory.
    radial_xy = src[:, :2]
    sod_v = torch.linalg.vector_norm(radial_xy, dim=1)
    sod = float(sod_v.mean())
    if sod <= 0 or not torch.allclose(sod_v, sod_v.new_full((n_views,), sod),
                                      rtol=0.0, atol=3.0):
        raise ValueError("katsevich() needs a constant source radius about the z axis")

    if angles is None:
        phi = torch.atan2(src[:, 1], src[:, 0])
        view_angles = torch.as_tensor(
            np.unwrap(phi.cpu().numpy()), dtype=torch.float64
        )
    else:
        view_angles = (
            angles.detach().to(device="cpu", dtype=torch.float64)
            if isinstance(angles, torch.Tensor)
            else torch.as_tensor(angles, dtype=torch.float64)
        ).reshape(-1)
        if view_angles.shape != (n_views,) or not torch.isfinite(view_angles).all():
            raise ValueError("angles must be a finite vector with one value per view")
    steps = view_angles[1:] - view_angles[:-1]
    if n_views < 2 or not torch.allclose(steps, steps.mean().expand_as(steps),
                                         rtol=1e-4, atol=1e-6):
        raise ValueError(
            "source angles must be uniformly sampled; for trajectories with "
            "per-view FFS offsets pass the nominal view angles via angles="
        )
    delta_s = float(steps.mean())
    if delta_s == 0.0:
        raise ValueError("source angles must advance between views")
    lambda_0 = float(view_angles[0])

    source_z = src[:, 2].to(torch.float64)
    if pitch is None:
        # least-squares slope of z over angle, about the mean
        a = view_angles - view_angles.mean()
        slope = float((a * (source_z - source_z.mean())).sum() / (a * a).sum())
        pitch_per_turn = 2.0 * np.pi * slope
    else:
        pitch_per_turn = float(pitch)
    if pitch_per_turn == 0.0:
        raise ValueError("pitch_per_turn must be nonzero for a helical scan")
    # The Katsevich formulation needs a canonical helix z = pitch*lambda/2pi;
    # the measured source z carries an arbitrary intercept which the caller
    # removes from both source z and voxel z internally.
    # Rigid axial source-detector translation (delta_z): only the source-z column
    # keeps its autograd edge; xy, angles, pitch and detector stay detached above.
    if trajectory[0].requires_grad:
        source_z = trajectory[0][:, 2].to(device="cpu", dtype=torch.float64)
    z_offset = (source_z - pitch_per_turn * view_angles / (2.0 * np.pi)).mean()
    z_offset = z_offset if z_offset.requires_grad else float(z_offset)

    # detector frame checks: det_u horizontal, det_v vertical, both unit norm
    u_norm = torch.linalg.vector_norm(det_u, dim=-1)
    v_norm = torch.linalg.vector_norm(det_v, dim=-1)
    if not torch.allclose(u_norm, u_norm.new_ones(n_views), atol=1e-4) \
            or not torch.allclose(v_norm, v_norm.new_ones(n_views), atol=1e-4):
        raise ValueError("det_u/det_v must be unit vectors")
    if not torch.allclose(det_v[:, :2], det_v.new_zeros((n_views, 2)), atol=1e-5) \
            or not torch.allclose(det_u[:, 2], det_u.new_zeros(n_views), atol=1e-5):
        raise ValueError("katsevich() needs an untilted detector (det_u horizontal, det_v vertical)")
    d_hat = det_center - src
    if not torch.allclose(d_hat[:, 2], d_hat.new_zeros(n_views), atol=3.0):
        raise ValueError("detector centre must lie near the source's transverse plane")
    sdd_v = torch.linalg.vector_norm(d_hat, dim=1)
    sdd = float(sdd_v.mean())
    if not torch.allclose(sdd_v, sdd_v.new_full((n_views,), sdd), rtol=0.0, atol=3.0):
        raise ValueError("katsevich() needs a constant source-to-detector distance")
    # det_u must be (anti-)parallel to the tangent direction of the orbit
    tangent_hat = torch.stack((-src[:, 1] / sod_v, src[:, 0] / sod_v,
                               src.new_zeros(n_views)), dim=1)
    align = (det_u * tangent_hat).sum(-1)
    if not torch.allclose(align.abs(), align.new_ones(n_views), atol=5e-3):
        raise ValueError("det_u must be tangential to the source orbit")

    # ---- detector sample coordinates --------------------------------------
    if detector_surface is None:
        mode = "flat" if str(detector).lower() == "flat" else "curve"
        u, v = _detector_grids((U, V), (du, dv))
        if mode == "curve":
            gamma = u / sdd
            offsets = torch.stack(
                (sdd * gamma.sin(), v, sdd * (1.0 - gamma.cos())), dim=-1
            )
        else:
            offsets = torch.stack((u, v, torch.zeros_like(u)), dim=-1)
    else:
        offsets = _surface_offsets(detector_surface, (U, V), (du, dv), n_views)
        mode = str(detector).lower()
    if mode not in ("curve", "flat", "auto"):
        raise ValueError("detector must be 'curve', 'flat' or 'auto'")

    # Project local surface offsets into each view's (inward, det_u, det_v) frame
    # using per-view scalar dot products (views, 4) instead of materializing
    # (views, U, V, 3) world coordinates for every view (saves GBs on clinical scans).
    inward = torch.stack(
        (-radial_xy / sod_v[:, None]).unbind(-1) + (src.new_zeros(n_views),), dim=-1
    )  # horizontal unit vector from the source toward the rotation axis
    normal = torch.linalg.cross(det_u, det_v, dim=-1)
    normal = normal / torch.linalg.vector_norm(normal, dim=-1, keepdim=True)
    tangent_off, vertical_off, depth_off = offsets.unbind(-1)  # each (U, V)

    def _frame_coeffs(basis: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            (
                (d_hat * basis).sum(-1),
                (det_u * basis).sum(-1),
                (det_v * basis).sum(-1),
                (normal * basis).sum(-1),
            ),
            dim=-1,
        )  # (views, 4)

    c_in = _frame_coeffs(inward)
    c_u = _frame_coeffs(det_u)
    c_v = _frame_coeffs(det_v)
    # Dimensionless view-invariance check (scale d_hat terms by 1/sdd so float32
    # orthogonal rounding ~5e-8*sdd stays far below 1e-6 while real FFS wobble
    # >= 1e-4 triggers the exact per-view chunked spread check).
    dimless = torch.cat(
        (
            c_in[:, :1] / sdd, c_in[:, 1:],
            c_u[:, :1] / sdd, c_u[:, 1:],
            c_v[:, :1] / sdd, c_v[:, 1:],
        ),
        dim=-1,
    )
    identical_views = bool((dimless - dimless[:1]).abs().max().item() <= 1e-6)

    def _eval_view_chunk(ci: torch.Tensor, cu: torch.Tensor, cv: torch.Tensor):
        proj_in = (
            ci[:, 0, None, None]
            + ci[:, 1, None, None] * tangent_off[None]
            + ci[:, 2, None, None] * vertical_off[None]
            + ci[:, 3, None, None] * depth_off[None]
        )
        proj_u = (
            cu[:, 0, None, None]
            + cu[:, 1, None, None] * tangent_off[None]
            + cu[:, 2, None, None] * vertical_off[None]
            + cu[:, 3, None, None] * depth_off[None]
        )
        proj_v = (
            cv[:, 0, None, None]
            + cv[:, 1, None, None] * tangent_off[None]
            + cv[:, 2, None, None] * vertical_off[None]
            + cv[:, 3, None, None] * depth_off[None]
        )
        return proj_in, proj_u, proj_v

    if mode == "auto":
        # Check cylinder geometry on view 0 (and last/mid view if varying).
        probe_idx = [0] if identical_views else sorted({0, n_views // 2, n_views - 1})
        p_in, p_u, _ = _eval_view_chunk(c_in[probe_idx], c_u[probe_idx], c_v[probe_idx])
        transverse = torch.sqrt(p_in * p_in + p_u * p_u)
        mode = (
            "curve"
            if torch.allclose(
                transverse,
                transverse.new_full(transverse.shape, sdd),
                rtol=1e-3,
                atol=1e-3,
            )
            else "flat"
        )

    def _coords_from_proj(proj_in: torch.Tensor, proj_u: torch.Tensor, proj_v: torch.Tensor):
        if mode == "curve":
            return torch.atan2(proj_u, proj_in), proj_v
        return sdd * proj_u / proj_in, sdd * proj_v / proj_in

    if identical_views:
        p_in, p_u, p_v = _eval_view_chunk(c_in[:1], c_u[:1], c_v[:1])
        col_one, row_one = _coords_from_proj(p_in, p_u, p_v)
        col_mean = col_one[0]
        row_mean = row_one[0]
        col_spread = 0.0
        row_spread = 0.0
    else:
        col_sum = torch.zeros((U, V), dtype=torch.float64, device=src.device)
        row_sum = torch.zeros((U, V), dtype=torch.float64, device=src.device)
        chunk = 32
        for s_i in range(0, n_views, chunk):
            e_i = min(s_i + chunk, n_views)
            p_in, p_u, p_v = _eval_view_chunk(c_in[s_i:e_i], c_u[s_i:e_i], c_v[s_i:e_i])
            cv_c, rv_c = _coords_from_proj(p_in, p_u, p_v)
            col_sum += cv_c.sum(dim=0)
            row_sum += rv_c.sum(dim=0)
        col_mean = col_sum / n_views
        row_mean = row_sum / n_views
        col_spread = 0.0
        row_spread = 0.0
        for s_i in range(0, n_views, chunk):
            e_i = min(s_i + chunk, n_views)
            p_in, p_u, p_v = _eval_view_chunk(c_in[s_i:e_i], c_u[s_i:e_i], c_v[s_i:e_i])
            cv_c, rv_c = _coords_from_proj(p_in, p_u, p_v)
            col_spread = max(col_spread, float((cv_c - col_mean).abs().max()))
            row_spread = max(row_spread, float((rv_c - row_mean).abs().max()))

    col_lim = (0.3 * abs(du) / sdd) if mode == "curve" else (0.3 * abs(du))
    row_lim = 0.3 * abs(dv)
    if col_spread > col_lim or row_spread > row_lim:
        raise ValueError(
            "detector coordinates vary between views beyond sub-pixel scale; "
            "single-helix katsevich() needs one shared detector grid"
        )
    if col_spread > 1e-4 or row_spread > 1e-4:
        warnings.warn(
            f"per-view detector coordinates vary by {col_spread:.2e}/"
            f"{row_spread:.2e} — averaged for the single-helix grid",
            UserWarning, stacklevel=2,
        )

    col_axis, du_step = _uniform_axis(col_mean.T.contiguous(), "column")
    row_axis, dw_step = _uniform_axis(row_mean.contiguous(), "row")

    flip_u = du_step < 0
    flip_v = dw_step < 0
    if flip_u:
        col_axis = torch.flip(col_axis, [0])
        du_step = -du_step
    if flip_v:
        row_axis = torch.flip(row_axis, [0])
        dw_step = -dw_step

    return HelixGeometry(
        view_angles=view_angles,
        source_z=source_z,
        lambda_0=lambda_0,
        delta_s=delta_s,
        sod=sod,
        sdd=sdd,
        pitch_per_turn=pitch_per_turn,
        z_offset=z_offset,
        detector_mode=mode,
        detector_cols=U,
        detector_rows=V,
        detector_psize_u=du_step,
        detector_psize_w=dw_step,
        col_coords=col_axis,
        row_coords=row_axis,
        flip_u=flip_u,
        flip_v=flip_v,
    )


def helical_trajectory(angles, source_z, *, sod, sdd, ffs_offsets=None,
                       device="cpu", dtype=torch.float32):
    """Ideal per-view cone frames of a helix, in diffct v2 layout.

    ``angles`` are the unwrapped source azimuths (rad) and ``source_z`` the
    measured source heights of the ``views`` views; the source orbits as
    ``(sod*cos a, sod*sin a, z)`` and the detector centre sits ``sdd`` further
    along the same radial direction. ``det_u`` is the orbit tangent and
    ``det_v`` is ``+z``.

    ``ffs_offsets`` optionally holds one ``(dphi, dz, drho)`` flying-focal-spot
    offset per view, applied to the source only, in reconstruction-world
    coordinates — the convention of ``KatNet.dataset.focal_spot.shifted_source``
    (for CT-PD/clinical data this is ``(focal_angle_offset,
    -focal_z_offset, focal_radius_offset)``). The detector frames keep the
    nominal positions, like ``diffct.clinical_geometry``.
    """
    def _to_f64(values):
        if isinstance(values, torch.Tensor):
            return values.detach().to(device=device, dtype=torch.float64)
        return torch.as_tensor(np.asarray(values, dtype=np.float64), device=device)

    a = _to_f64(angles)
    z = _to_f64(source_z)
    if a.shape != z.shape or a.ndim != 1 or a.numel() < 2:
        raise ValueError("angles and source_z must be vectors of equal length >= 2")
    nominal = torch.stack((sod * a.cos(), sod * a.sin(), z), dim=1)
    src = nominal
    if ffs_offsets is not None:
        o = _to_f64(ffs_offsets)
        if o.shape != (a.numel(), 3) or not torch.isfinite(o).all():
            raise ValueError("ffs_offsets must be finite (views, 3): (dphi, dz, drho)")
        phi = a + o[:, 0]
        rho = sod + o[:, 2]
        src = torch.stack((rho * phi.cos(), rho * phi.sin(), z + o[:, 1]), dim=1)
    inward = torch.stack((-a.cos(), -a.sin(), torch.zeros_like(a)), dim=1)
    det_center = nominal + sdd * inward
    det_u = torch.stack((-a.sin(), a.cos(), torch.zeros_like(a)), dim=1)
    det_v = torch.stack((torch.zeros_like(a), torch.zeros_like(a),
                       torch.ones_like(a)), dim=1)
    return tuple(t.to(dtype) for t in (src, det_center, det_u, det_v))


def cylindrical_surface(sdd, *, offset=(0.0, 0.0), bend=1.0):
    """diffct-style ``surface(u, v)`` for a cylinder of radius ``sdd`` about
    each view's source.

    ``offset=(off_u, off_v)`` shifts which stored pixel sits on the central
    ray — the equivalent of a calibrated ``central_element``. ``u`` is arc
    length at the detector and ``v`` the axial height, both in the surface's
    local millimetre coordinates.

    ``bend`` is the sign of the normal-direction component: the default
    matches :func:`helical_trajectory`, whose ``det_u x det_v`` normal points
    back toward the source. Frames with the opposite normal (e.g.
    ``diffct.clinical_geometry``, whose ``det_u`` runs against the orbit
    tangent) need ``bend=-1``.
    """
    off_u, off_v = (float(v) for v in offset)
    sdd = float(sdd)
    bend = float(bend)

    def surface(u, v):
        gamma = (u - off_u) / sdd
        return torch.stack(
            (sdd * gamma.sin(), v - off_v, bend * sdd * (1.0 - gamma.cos())), dim=-1
        )

    return surface


def flat_surface(*, offset=(0.0, 0.0)):
    """diffct-style ``surface(u, v)`` for a flat panel; ``offset`` shifts the
    stored-pixel origin like :func:`cylindrical_surface`."""
    off_u, off_v = (float(v) for v in offset)

    def surface(u, v):
        return torch.stack((u - off_u, v - off_v, torch.zeros_like(u)), dim=-1)

    return surface


def clinical_ffs_offsets(scan) -> torch.Tensor:
    """``(views, 3)`` world-frame FFS offsets from a ``ClinicalScan``-like
    object (diffct ``clinical_geometry``): ``(focal_angle_offset, -focal_z_offset,
    focal_radius_offset)`` — the z sign flips because the reconstruction world
    reverses the stored axial direction, KatNet's standing convention."""
    dphi = np.asarray(scan.focal_angle_offset, dtype=np.float64)
    dz = -np.asarray(scan.focal_z_offset, dtype=np.float64)
    drho = np.asarray(scan.focal_radius_offset, dtype=np.float64)
    return torch.from_numpy(np.stack((dphi, dz, drho), axis=1))


__all__ = [
    "HelixGeometry",
    "clinical_ffs_offsets",
    "cylindrical_surface",
    "extract_helix_geometry",
    "flat_surface",
    "helical_trajectory",
]
