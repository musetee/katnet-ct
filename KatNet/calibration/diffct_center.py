"""Learn the detector column centre from raw helical projections with diffct.

The scanner cards place the central detector column at the DICOM
``DetectorCentralElement`` plus a fixed per-scanner offset. This module
estimates the centre of each scan from its own projections, without reference
images. It minimizes the data misfit of a least-squares reconstruction,

    f(c) = min_x 0.5 * ||A(c) x - b||^2,

where ``A(c)`` is a diffct cone-beam projector of the measured helical
trajectory (including flying focal spot shifts) with a cylindrical detector
whose column centre is ``c``. Each round solves for ``x`` with warm-started
CGLS at the current ``c``, then differentiates the misfit with respect to
``c`` at that fixed ``x`` (envelope theorem) and takes a secant step.

``c`` uses KatNet's own convention: it is the value assigned to
``geometry.detector_cols_center`` for the loaded (column-reversed) sinogram,
so the result is passed unchanged to ``load_reconstruction_scan``.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from KatNet.dataset.focal_spot import shifted_source

logger = logging.getLogger(__name__)

FOV_RADIUS_MM = 250.0


@dataclass
class CenterCalibration:
    detector_cols_center: float
    initial_detector_cols_center: float
    converged: bool
    views: int
    volume_shape: tuple[int, int, int]
    seconds: float
    gradient_check: dict = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _cylindrical(radius, angle, z):
    return torch.stack((-radius * angle.sin(), radius * angle.cos(), z), 1)


def helical_trajectory(proj_parser, views: np.ndarray, center_z: float, device) -> tuple[torch.Tensor, ...]:
    """Source, detector centre and detector axes of ``views`` in diffct world coordinates (mm).

    Follows the DICOM-CT-PD convention: the focal spot lies at radius ``dso``,
    angle ``phi`` and axial position ``z``; the source adds the flying focal
    spot shifts; the cylindrical detector is centred on the nominal focal spot
    at distance ``dsd``.
    """
    def take(values):
        return torch.as_tensor(np.asarray(values, dtype=np.float64)[views], device=device)

    phi, z = take(proj_parser.angles), take(proj_parser.z_positions) - center_z
    dphi, dz, drho = take(proj_parser.dangles), take(proj_parser.dz), take(proj_parser.drho)
    rho, sdd = float(proj_parser.dso), float(proj_parser.dsd)
    source = shifted_source(rho, phi + torch.pi / 2, z, dphi, dz, drho)
    focal = _cylindrical(torch.full_like(phi, rho), phi, z)
    zero = torch.zeros_like(phi)
    toward_axis = torch.stack((phi.sin(), -phi.cos(), zero), 1)
    detector = focal + sdd * toward_axis
    u_axis = torch.stack((phi.cos(), phi.sin(), zero), 1)
    v_axis = torch.stack((zero, zero, torch.ones_like(phi)), 1)
    return tuple(t.float() for t in (source, detector, u_axis, v_axis))


def build_projector(proj_parser, views: np.ndarray, center_z: float, volume_shape: tuple[int, int, int],
                    detector_cols_center: torch.Tensor, *, voxel_size: float = 1.0):
    """diffct Projector for KatNet's sinogram layout, transposed to (views, columns, rows).

    Column ``j`` of the loaded sinogram has fan angle ``-(j - cols + c) * du / dsd``
    in diffct's frame, the negative of KatNet's ``col_coords[j]``. Detector
    rows keep their DICOM order and point against the world z axis.
    """
    from diffct import Projector

    cols, rows = int(proj_parser.nu), int(proj_parser.nv)
    du, dv, sdd = float(proj_parser.du), float(proj_parser.dv), float(proj_parser.dsd)
    row_offset = (float(proj_parser.det_central_element[1]) - 1) - (rows / 2 - 0.5)
    device = detector_cols_center.device

    def surface(u, v):
        u, v = u.to(device), v.to(device)
        column = u / du + cols / 2 - 0.5
        gamma = -(column - cols + detector_cols_center) * du / sdd
        offsets = torch.stack((sdd * gamma.sin(), -(v - row_offset * dv), sdd * (gamma.cos() - 1)), -1)
        return offsets.to(dtype=torch.float32)

    trajectory = helical_trajectory(proj_parser, views, center_z, device)
    return Projector(trajectory, volume_shape, (cols, rows), detector_spacing=(du, dv),
                     voxel_spacing=voxel_size, detector_surface=surface)


def learn_detector_cols_center(
    loaded,
    *,
    reverse_projection_order: bool = False,
    initial_center: float | None = None,
    half_slab_mm: float = 40.0,
    slab_center_mm: float | None = None,
    volume_size: int = 512,
    voxel_size: float = 1.0,
    rounds: int = 8,
    cgls_iterations: int = 10,
    max_step: float = 1.0,
    step_tolerance: float = 0.01,
    device: torch.device | str = "cuda",
) -> CenterCalibration:
    """Estimate ``detector_cols_center`` of one scan from its projections.

    ``loaded`` is the result of ``KatNet.io.load_reconstruction_scan`` and
    ``reverse_projection_order`` must match the value used to load it. The
    estimate uses the views whose focal spot lies within ``half_slab_mm`` of
    ``slab_center_mm`` (default: middle of the scan) and a volume covering
    their cone. It starts from the scanner card value unless
    ``initial_center`` is given.
    """
    from diffct import cgls

    start_time = time.perf_counter()
    device = torch.device(device)
    parser = loaded.proj_parser
    sinogram = loaded.sinogram
    count = sinogram.shape[0]
    if sinogram.shape[1:] != (int(parser.nv), int(parser.nu)):
        raise ValueError(f"Sinogram shape {sinogram.shape} does not match the detector "
                         f"({parser.nv} rows, {parser.nu} columns)")
    if len(parser.angles) != count:
        raise ValueError(f"{count} projections but {len(parser.angles)} header angles")

    z = np.asarray(parser.z_positions, dtype=np.float64)
    middle = 0.5 * (z.min() + z.max()) if slab_center_mm is None else float(slab_center_mm)
    views = np.flatnonzero(np.abs(z - middle) < half_slab_mm)
    if views.size < int(parser.rotview):
        raise ValueError(f"Only {views.size} views within {half_slab_mm} mm of z={middle:.1f} mm; "
                         f"at least one rotation ({parser.rotview} views) is required")
    rows = int(parser.nv)
    margin = math.ceil(rows / 2 * float(parser.dv) * (float(parser.dso) + FOV_RADIUS_MM) / float(parser.dsd)
                       + np.abs(np.asarray(parser.dz)).max())
    depth = int(math.ceil(2 * (half_slab_mm + margin) / voxel_size))
    volume_shape = (depth, volume_size, volume_size)

    sinogram_index = count - 1 - views if reverse_projection_order else views
    hu_factor = float(loaded.geometry.hu_factor)
    measured = torch.from_numpy(np.ascontiguousarray(sinogram[sinogram_index].transpose(0, 2, 1)))
    measured = measured.to(device).div_(hu_factor)  # water units keep CGLS well scaled

    center = float(loaded.geometry.detector_cols_center if initial_center is None else initial_center)
    logger.info("Learning detector column centre: %d views around z=%.1f mm, volume %s at %.2f mm, start %.4f",
                views.size, middle, volume_shape, voxel_size, center)

    def projector(value, requires_grad=False):
        tensor = torch.tensor(value, dtype=torch.float64, device=device, requires_grad=requires_grad)
        return tensor, build_projector(parser, views, middle, volume_shape, tensor, voxel_size=voxel_size)

    def misfit(value, volume):
        with torch.no_grad():
            _, operator = projector(value)
            return 0.5 * (operator.project(volume) - measured).double().square().sum().item()

    def misfit_and_gradient(value, volume):
        tensor, operator = projector(value, requires_grad=True)
        loss = 0.5 * (operator.project(volume) - measured).double().square().sum()
        return loss.item(), torch.autograd.grad(loss, tensor)[0].item()

    volume, previous, history, gradient_check, converged = None, None, [], {}, False
    for round_index in range(rounds):
        round_start = time.perf_counter()
        with torch.no_grad():
            _, operator = projector(center)
            result = cgls(operator, measured, cgls_iterations, x0=volume)
        volume = result.volume
        loss, gradient = misfit_and_gradient(center, volume)
        if round_index == 0:
            delta = 0.05
            finite_difference = (misfit(center + delta, volume) - misfit(center - delta, volume)) / (2 * delta)
            gradient_check = dict(center=center, autograd=gradient, finite_difference=finite_difference,
                                  relative_difference=abs(gradient - finite_difference)
                                  / max(abs(finite_difference), 1e-30))
            logger.info("Gradient check at %.4f: autograd %.6g, finite difference %.6g",
                        center, gradient, finite_difference)
        if previous is None:
            step = -0.25 * math.copysign(1.0, gradient)
        else:
            curvature = (gradient - previous[1]) / (center - previous[0])
            step = -gradient / curvature if curvature > 0 else -0.25 * math.copysign(1.0, gradient)
        step = max(-max_step, min(max_step, step))
        history.append(dict(round=round_index, center=center, loss=loss, gradient=gradient,
                            cgls_relative_residual=result.residual_history[-1] / result.residual_history[0],
                            seconds=time.perf_counter() - round_start))
        logger.info("Round %d: centre %.4f, misfit %.6g, gradient %.6g, next step %+.4f",
                    round_index, center, loss, gradient, step)
        previous = (center, gradient)
        if abs(step) < step_tolerance:
            converged = True
            break
        center += step

    return CenterCalibration(
        detector_cols_center=center,
        initial_detector_cols_center=float(loaded.geometry.detector_cols_center if initial_center is None
                                           else initial_center),
        converged=converged, views=int(views.size), volume_shape=volume_shape,
        seconds=time.perf_counter() - start_time, gradient_check=gradient_check, history=history,
    )
