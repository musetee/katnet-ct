r"""Standalone diffct SIRT or CGLS reconstruction using KatNet scanner geometry.

The script reads projection DICOMs and the same reconstruction geometry used
by KatNet, converts that geometry to a diffct cone-beam projector with the
cylindrical detector, and runs diffct's row/column-normalized SIRT (default)
or CGLS (``--algorithm cgls``) on the GPU.
It is intentionally independent of ``recon_batch``.

python -m KatNet.baseline.recon_sirt `
  --proj-folder path/to/projection_dicoms `
  --img-folder path/to/image_dicoms `
  --output-dir "outputs\sirt" `
  --iterations 20 `
  --gpu-id 1
"""

from __future__ import annotations
import argparse
import csv
import json
import logging
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

from KatNet.logging_utils import add_logging_arguments, configure_logging_from_args

logger = logging.getLogger(__spec__.name if __spec__ is not None else __name__)

GPU_MEMORY_LOG_COLUMNS = (
    "timestamp",
    "gpu_index",
    "gpu_name",
    "memory_used_mib",
    "memory_total_mib",
    "gpu_utilization_percent",
)


def _nvidia_smi_device_id(gpu_id: int) -> str:
    """Map the logical GPU index through CUDA_VISIBLE_DEVICES when present."""
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_devices is None:
        return str(gpu_id)
    device_ids = [value.strip() for value in visible_devices.split(",")]
    if gpu_id >= len(device_ids) or not device_ids[gpu_id]:
        raise ValueError(
            f"GPU index {gpu_id} is not present in CUDA_VISIBLE_DEVICES="
            f"{visible_devices!r}"
        )
    return device_ids[gpu_id]


def _gpu_memory_log_stats(path: Path | None) -> tuple[int, float | None]:
    """Return the number of valid samples and peak device memory from a log."""
    if path is None or not path.is_file():
        return 0, None
    values = []
    try:
        with path.open("r", newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                try:
                    values.append(float(row["memory_used_mib"]))
                except (KeyError, TypeError, ValueError):
                    continue
    except OSError:
        logger.debug("Could not read GPU memory log", exc_info=True)
        return 0, None
    return len(values), max(values) if values else None


class _NvidiaSmiMemoryMonitor:
    """Sample device-wide NVIDIA memory while the reconstruction runs."""

    def __init__(self, path: Path | None, gpu_id: int, interval_seconds: float):
        self.path = path
        self.gpu_id = gpu_id
        self.interval_seconds = interval_seconds
        self.process = None
        self.stream = None

    def start(self) -> bool:
        if self.path is None:
            return False
        executable = shutil.which("nvidia-smi")
        if executable is None:
            logger.warning(
                "GPU memory monitoring disabled because nvidia-smi was not found"
            )
            return False

        try:
            device_id = _nvidia_smi_device_id(self.gpu_id)
        except ValueError as exc:
            logger.warning("GPU memory monitoring disabled: %s", exc)
            return False

        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size == 0:
            with self.path.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(GPU_MEMORY_LOG_COLUMNS)
        self.stream = self.path.open("a", newline="", encoding="utf-8")
        interval_ms = max(100, int(round(self.interval_seconds * 1000.0)))
        command = [
            executable,
            "--query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
            f"--id={device_id}",
            f"--loop-ms={interval_ms}",
        ]
        try:
            self.process = subprocess.Popen(
                command,
                stdout=self.stream,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            self.stream.close()
            self.stream = None
            logger.warning("GPU memory monitoring could not start: %s", exc)
            return False

        logger.info(
            "Sampling device-wide GPU memory every %.3f seconds to %s",
            self.interval_seconds,
            self.path,
        )
        return True

    def stop(self) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5.0)
            self.process = None
        if self.stream is not None:
            self.stream.flush()
            self.stream.close()
            self.stream = None

        peak_memory_mib = self._peak_memory_mib()
        if peak_memory_mib is not None:
            logger.info(
                "Peak sampled device-wide GPU memory: %.1f MiB (log: %s)",
                peak_memory_mib,
                self.path,
            )

    def _peak_memory_mib(self) -> float | None:
        return _gpu_memory_log_stats(self.path)[1]




def load_scan(args: argparse.Namespace):
    """Load projections and construct the shared KatNet reconstruction geometry."""
    from KatNet.io import load_reconstruction_scan

    loaded = load_reconstruction_scan(
        proj_folder=args.proj_folder,
        img_folder=args.img_folder,
        load_reference_images=False,
        reverse_projection_order=True,
        projection_downsample_factor=args.projection_downsample_factor,
        image_shape=args.image_shape,
        image_position_first=args.image_position_first,
        image_position_last=args.image_position_last,
        z_pixel_spacing=args.z_pixel_spacing,
        table_height=args.table_height,
        reconstruction_target_center=args.reconstruction_target_center,
        pixel_spacing=args.pixel_spacing,
    )
    geometry = loaded.geometry
    geometry.ffs_reverse_views = True
    volume_shape = (
        int(np.asarray(geometry.z_coord).size),
        int(np.asarray(geometry.y_coord).size),
        int(np.asarray(geometry.x_coord).size),
    )
    logger.info(
        "Loaded %d projections with shared KatNet geometry; reconstruction shape=%s",
        int(geometry.total_projs),
        volume_shape,
    )
    return loaded.sinogram, volume_shape, geometry, loaded.proj_parser


def _center_and_step(coordinates: np.ndarray, fallback_step: float, name: str) -> tuple[float, float]:
    """Centre and median step of detector coordinates; warns when they are not uniform."""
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
            name, step, maximum_deviation,
        )
    return center, step


def reconstruction_voxel_spacing_mm(
    geometry: SimpleNamespace,
) -> tuple[float, float, float]:
    """Calculate positive ``(z, y, x)`` spacing from reconstruction coordinates."""

    def coordinate_spacing(
        coordinates: np.ndarray, fallback_spacing: float, name: str
    ) -> float:
        coordinates = np.asarray(coordinates, dtype=np.float64)
        if coordinates.size == 0 or not np.isfinite(coordinates).all():
            raise ValueError(f"{name} coordinates must be finite and non-empty")
        if coordinates.size == 1:
            spacing = abs(float(fallback_spacing))
        else:
            differences = np.abs(np.diff(coordinates))
            spacing = float(np.median(differences))
            if not np.allclose(
                differences, spacing, rtol=1.0e-4, atol=1.0e-6
            ):
                raise ValueError(f"{name} coordinates must be uniformly spaced")
        if spacing <= 0.0 or not np.isfinite(spacing):
            raise ValueError(f"{name} spacing must be finite and positive")
        return spacing

    spacing_x = coordinate_spacing(
        geometry.x_coord, geometry.phantom_voxel_size_xy, "X"
    )
    spacing_y = coordinate_spacing(
        geometry.y_coord, geometry.phantom_voxel_size_xy, "Y"
    )
    spacing_z = coordinate_spacing(
        geometry.z_coord, geometry.phantom_voxel_size_z, "Z"
    )
    return spacing_z, spacing_y, spacing_x


def build_projector(geometry: SimpleNamespace, proj_parser, volume_shape: tuple[int, int, int],
                    voxel_size: float, volume_center: np.ndarray, device: torch.device,
                    *, apply_ffs: bool = True, **projector_options):
    """diffct projector of the KatNet helical geometry for a cubic-voxel volume.

    ``build_geometry_dict`` stores curved-detector transverse coordinates in
    angular units and detector-row coordinates in millimetres. Those arrays
    are used directly so scanner-specific centre offsets and axis directions
    are preserved; ``proj_parser`` supplies only singleton-axis fallbacks.
    A curved detector is a cylinder of radius ``sdd`` about the source; its
    column coordinate is arc length. World coordinates are shifted so that
    ``volume_center`` lies at the volume origin. ``projector_options`` go to
    ``diffct.Projector``, e.g. ``distributed=True``.
    """
    from diffct import Projector
    from KatNet.dataset.focal_spot import shifted_source

    sod = float(geometry.sod)
    sdd = float(geometry.sdd)
    detector_rows = int(geometry.detector_rows)
    detector_cols = int(geometry.detector_cols)
    col_coords = np.asarray(geometry.col_coords, dtype=np.float64)
    row_coords = np.asarray(geometry.row_coords, dtype=np.float64)
    if col_coords.shape != (detector_cols,):
        raise ValueError(f"geometry.col_coords has shape {col_coords.shape}; expected ({detector_cols},)")
    if row_coords.shape != (detector_rows,):
        raise ValueError(f"geometry.row_coords has shape {row_coords.shape}; expected ({detector_rows},)")
    beta_center, beta_step = _center_and_step(col_coords, float(proj_parser.du) / sdd, "Column")
    row_center_mm, row_step_mm = _center_and_step(row_coords, float(proj_parser.dv), "Row")

    angles = torch.as_tensor(np.asarray(geometry.source_pos, dtype=np.float64) + float(geometry.lambda_0),
                             device=device)
    z_shift = torch.as_tensor(np.asarray(geometry.gantry_movements, dtype=np.float64)
                              + float(geometry.gantry_begin_z), device=device)
    if angles.shape != z_shift.shape:
        raise ValueError("Source angle and z-position arrays must have equal length")
    cos_a, sin_a, zero = angles.cos(), angles.sin(), torch.zeros_like(angles)
    center = torch.as_tensor(volume_center, dtype=torch.float64, device=device)
    source = torch.stack((sod * cos_a, sod * sin_a, z_shift), 1) - center
    inward = torch.stack((-cos_a, -sin_a, zero), 1)
    tangent = torch.stack((-sin_a, cos_a, zero), 1)
    center_ray = inward * math.cos(beta_center) + tangent * math.sin(beta_center)
    detector = source + sdd * center_ray
    detector[:, 2] += row_center_mm
    column_tangent = -inward * math.sin(beta_center) + tangent * math.cos(beta_center)
    u_axis = column_tangent * math.copysign(1.0, beta_step)
    v_axis = torch.stack((zero, zero, torch.full_like(angles, math.copysign(1.0, row_step_mm))), 1)
    trajectory = tuple(t.float() for t in (source, detector, u_axis, v_axis))
    shifts = []
    for name in ("dangles", "dz", "drho"):
        values = np.asarray(getattr(proj_parser, name, np.zeros(len(angles))), dtype=np.float64)
        if values.shape != (len(angles),) or not np.isfinite(values).all():
            raise ValueError(f"FFS {name} must contain one finite shift per view")
        if getattr(geometry, "ffs_reverse_views", False):
            values = values[::-1].copy()
        shifts.append(torch.as_tensor(values, device=device))
    logger.info("FFS %s: dphi [%.8g, %.8g] rad, dz [%.8g, %.8g] mm, drho [%.8g, %.8g] mm",
                "applied" if apply_ffs and any(torch.any(s != 0) for s in shifts) else "not applied",
                *(float(v) for s in shifts for v in (s.min(), s.max())))
    if apply_ffs and any(torch.any(s != 0) for s in shifts):
        # KatNet's reconstruction world reverses the DICOM axial direction.
        corrected = shifted_source(sod, angles, z_shift, shifts[0], -shifts[1], shifts[2]) - center
        trajectory = (corrected.float(), *trajectory[1:])

    surface = None
    if getattr(geometry, "detector_mode", None) == "curve":
        # The surface normal is cross(u, v); bend the detector towards the source.
        toward_source = float(torch.dot(torch.linalg.cross(u_axis[0], v_axis[0]), -center_ray[0]))
        bend = math.copysign(sdd, toward_source)

        def surface(u, v):
            u, v = u.to(device), v.to(device)
            gamma = u / sdd
            return torch.stack((sdd * gamma.sin(), v, bend * (1 - gamma.cos())), -1).float()

    return Projector(trajectory, volume_shape, (detector_cols, detector_rows),
                     detector_spacing=(abs(beta_step) * sdd, abs(row_step_mm)),
                     voxel_spacing=voxel_size, detector_surface=surface, **projector_options)


def solver_grid(geometry: SimpleNamespace, *, padded: bool = True) -> SimpleNamespace:
    """Cubic solver lattice covering the image, optionally the detector FOV and helix cone."""
    spacing_z, spacing_y, step = reconstruction_voxel_spacing_mm(geometry)
    if not math.isclose(step, spacing_y, rel_tol=1.0e-4):
        raise ValueError(f"In-plane spacings differ ({spacing_y}, {step}); cubic voxels need equal x/y spacing")
    sod, sdd = float(geometry.sod), float(geometry.sdd)
    beta = np.asarray(geometry.col_coords, dtype=np.float64)
    rows = np.asarray(geometry.row_coords, dtype=np.float64)
    half_column = 0.5 * float(np.abs(np.diff(beta)).max(initial=0.0))
    half_row = 0.5 * float(np.abs(np.diff(rows)).max(initial=0.0))
    detector_mode = getattr(geometry, "detector_mode", "curve")
    if detector_mode == "flat":
        alpha_max = math.atan((float(np.abs(beta).max()) + half_column) / sdd)
    else:
        alpha_max = min(0.5 * math.pi - 1.0e-6, float(np.abs(beta).max()) + half_column)
    radius = sod * math.sin(alpha_max)

    def padding(low, high, target_low, target_high):
        if not padded:
            return 0, 0
        return (max(0, math.ceil((low - target_low) / step - 1.0e-6)),
                max(0, math.ceil((target_high - high) / step - 1.0e-6)))

    axes = {}
    for name in ("x", "y"):
        coords = np.asarray(getattr(geometry, f"{name}_coord"), dtype=np.float64)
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
    source_z = np.asarray(geometry.gantry_movements, dtype=np.float64) + float(geometry.gantry_begin_z)
    inner_reach = max(0.0, sod - r_corner) / sdd
    outer_reach = (sod + r_corner) / sdd
    w_low = float(rows.min() - half_row)
    w_high = float(rows.max() + half_row)
    ray_low = float(source_z.min() + min(w_low * inner_reach, w_low * outer_reach))
    ray_high = float(source_z.max() + max(w_high * inner_reach, w_high * outer_reach))
    z_coord = np.asarray(geometry.z_coord, dtype=np.float64)
    image_low = float(z_coord.min()) - 0.5 * spacing_z
    image_depth = int(math.ceil((float(z_coord.max()) + 0.5 * spacing_z - image_low) / step - 1.0e-6))
    before, after = padding(image_low, image_low + image_depth * step, ray_low, ray_high)
    z_start = image_low - before * step
    depth = before + image_depth + after
    (x_start, x_before, nx, width), (y_start, y_before, ny, height) = axes["x"], axes["y"]
    center_z = z_start + 0.5 * depth * step if padded else 0.5 * (float(z_coord.min()) + float(z_coord.max()))
    return SimpleNamespace(
        step=step, shape=(depth, height, width),
        center=np.array([x_start + 0.5 * width * step, y_start + 0.5 * height * step, center_z]),
        z_start=z_start, image_y=slice(y_before, y_before + ny), image_x=slice(x_before, x_before + nx),
        field_of_view_radius=radius,
        padding_zyx=[[before, after], [y_before, height - y_before - ny], [x_before, width - x_before - nx]],
    )


def resample_to_slices(volume: torch.Tensor, z_start: float, step: float, z_coord: np.ndarray) -> torch.Tensor:
    """Linear resampling along z from a cubic grid (increasing z from ``z_start``) to KatNet's slice centres."""
    depth = volume.shape[0]
    cube_z = z_start + (np.arange(depth) + 0.5) * step
    position = np.clip(np.interp(z_coord, cube_z, np.arange(depth)), 0, depth - 1)
    lower = np.floor(position).astype(np.int64)
    upper = np.minimum(lower + 1, depth - 1)
    weight = torch.as_tensor(position - lower, dtype=torch.float32, device=volume.device).view(-1, 1, 1)
    return ((1 - weight) * volume[torch.as_tensor(lower, device=volume.device)]
            + weight * volume[torch.as_tensor(upper, device=volume.device)])


def run_sirt(
    sinogram: np.ndarray,
    geometry: SimpleNamespace,
    proj_parser,
    *,
    iterations: int,
    gpu_id: int,
    initial_value: float,
    min_constraint: float | None,
    max_constraint: float | None,
    gpu_memory_log_path: Path | None = None,
    gpu_memory_sample_interval_seconds: float = 1.0,
    algorithm: str = "sirt",
    apply_ffs: bool = True,
    padded: bool = True,
    check_every: int = 20,
) -> tuple[np.ndarray, dict]:
    """Run diffct SIRT or CGLS and return the volume on KatNet's (z, y, x) grid.

    diffct's native kernels use cubic voxels, so the volume uses the in-plane
    spacing along z as well and is linearly resampled to the requested slices.
    CGLS is unconstrained: clamping its iterates would break the conjugate
    directions, so the min/max constraints apply to SIRT only.
    """
    from diffct import cgls, sirt

    if check_every <= 0:
        raise ValueError("--check-every must be positive")
    name = algorithm.upper()
    if algorithm == "cgls" and (min_constraint not in (None, 0.0) or max_constraint is not None):
        logger.warning("CGLS is unconstrained; ignoring --min-constraint/--max-constraint")

    device = torch.device("cuda", int(gpu_id))
    grid = solver_grid(geometry, padded=padded)
    volume_shape, spacing_x = grid.shape, grid.step
    start = time.perf_counter()
    operator = build_projector(geometry, proj_parser, volume_shape, spacing_x, grid.center, device,
                               apply_ffs=apply_ffs)
    logger.info("Solver grid: %s, padding z/y/x %s, FOV radius %.3f mm",
                "padded" if padded else "image", grid.padding_zyx, grid.field_of_view_radius)
    logger.info("diffct projector: %d views, detector %s, volume %s at %.4f mm, built in %.1f s",
                operator.projection_shape[0], operator.detector_shape, volume_shape, spacing_x,
                time.perf_counter() - start)
    measured = torch.from_numpy(np.ascontiguousarray(sinogram.transpose(0, 2, 1))).to(device)
    measured_norm = max(float(torch.linalg.vector_norm(measured)), 1.0e-30)
    normal_norm = max(float(torch.linalg.vector_norm(operator.backproject(measured))), 1.0e-30)
    x0 = torch.full(volume_shape, float(initial_value), device=device)
    clamp_in_callback = algorithm == "sirt" and ((min_constraint not in (None, 0.0)) or max_constraint is not None)
    last = [0.0]

    def progress(iteration, residual, volume):
        if clamp_in_callback:
            volume.clamp_(min=min_constraint, max=max_constraint)
        now = time.perf_counter() - start
        step, last[0] = now - last[0], now
        logger.info("%s iteration %d/%d: relative residual %.6g, %.2f s/it, %.0f s elapsed, ETA %.0f s",
                    name, iteration, iterations, residual / measured_norm, step, now, step * (iterations - iteration))
        if iteration == 1 or iteration % check_every == 0 or iteration == iterations:
            eta = float(torch.linalg.vector_norm(operator.backproject(measured - operator.project(volume)))) / normal_norm
            logger.info("%s iteration %d/%d: relative normal-equation residual %.6g", name, iteration, iterations, eta)

    memory_monitor = _NvidiaSmiMemoryMonitor(gpu_memory_log_path, gpu_id, gpu_memory_sample_interval_seconds)
    memory_monitor.start()
    try:
        start = time.perf_counter()
        logger.info("diffct %s: %d iterations started", name, iterations)
        if algorithm == "cgls":
            result = cgls(operator, measured, int(iterations), x0=x0, rtol=0.0, callback=progress)
        else:
            result = sirt(operator, measured, int(iterations), x0=x0, rtol=0.0,
                          nonnegative=min_constraint == 0.0, callback=progress)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    finally:
        memory_monitor.stop()
    logger.info("diffct %s: %d iterations in %.3f s, relative residual %.6g",
                name, result.iterations, elapsed, result.residual_history[-1] / measured_norm)

    recon = resample_to_slices(result.volume[:, grid.image_y, grid.image_x], grid.z_start,
                               spacing_x, geometry.z_coord)
    stats = dict(iterations=int(result.iterations), seconds=elapsed,
                 relative_residual=float(result.residual_history[-1] / measured_norm),
                 relative_normal_residual=float(torch.linalg.vector_norm(
                     operator.backproject(measured - operator.project(result.volume)))) / normal_norm,
                 ffs_enabled=apply_ffs, padded_solver_grid=padded, padding_zyx=grid.padding_zyx,
                 cubic_volume_shape=list(volume_shape), cubic_voxel_mm=spacing_x)
    return recon.cpu().numpy().astype(np.float32, copy=False), stats


def _resolve_dicom_window(args: argparse.Namespace) -> tuple[float | None, float | None]:
    window_center = window_width = None
    if args.dicom_window is not None:
        window_low, window_high = args.dicom_window
        if window_high <= window_low:
            raise ValueError("--dicom-window HIGH must be greater than LOW")
        window_center = 0.5 * (window_low + window_high)
        window_width = window_high - window_low
        logger.info(
            "Saving DICOM with WindowCenter=%.3f, WindowWidth=%.3f",
            window_center,
            window_width,
        )
    return window_center, window_width


def _postprocess(recon: np.ndarray, geometry: SimpleNamespace, args: argparse.Namespace) -> np.ndarray:
    if not args.no_hu_calibration:
        hu_factor = float(geometry.hu_factor)
        recon = 1000.0 * (recon - hu_factor) / hu_factor
    if getattr(geometry, "flip_x_direction", False):
        recon = np.flip(recon, axis=2).copy()
    return recon


def save_reconstruction(recon: np.ndarray, output_dir: Path, args: argparse.Namespace, prefix: str) -> Path:
    """Save DICOM slices (``--save-dicom``) or ``output-dir/reconstruction.tiff``; return the path."""
    if args.save_dicom:
        from KatNet.io import _save_dicom_volume

        window_center, window_width = _resolve_dicom_window(args)
        reconstruction_path = output_dir / args.output_subfolder
        _save_dicom_volume(recon.astype(np.float32, copy=False), reconstruction_path, prefix=prefix,
                           window_center=window_center, window_width=window_width)
    else:
        from KatNet.io import save_tiff

        reconstruction_path = output_dir / "reconstruction.tiff"
        save_tiff(reconstruction_path, recon)
    return reconstruction_path


def sirt_recon(args: argparse.Namespace) -> Path:
    """Run standalone helical SIRT reconstruction and save outputs."""
    if args.iterations <= 0:
        raise ValueError("--iterations must be positive")
    if args.gpu_id < 0:
        raise ValueError("--gpu-id must be nonnegative")
    if args.projection_downsample_factor <= 0:
        raise ValueError("--projection-downsample-factor must be positive")
    if (
        not np.isfinite(args.gpu_memory_sample_interval_seconds)
        or args.gpu_memory_sample_interval_seconds <= 0.0
    ):
        raise ValueError("--gpu-memory-sample-interval-seconds must be positive")
    if not np.isfinite(args.initial_value):
        raise ValueError("--initial-value must be finite")
    if args.min_constraint is not None and not np.isfinite(args.min_constraint):
        raise ValueError("--min-constraint must be finite when provided")
    if args.max_constraint is not None and not np.isfinite(args.max_constraint):
        raise ValueError("--max-constraint must be finite when provided")
    if (
        args.min_constraint is not None
        and args.max_constraint is not None
        and args.max_constraint <= args.min_constraint
    ):
        raise ValueError("--max-constraint must be greater than --min-constraint")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gpu_memory_log_path = None if args.no_gpu_memory_monitor else output_dir / "gpu_memory.csv"
    if gpu_memory_log_path is not None:
        with gpu_memory_log_path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(GPU_MEMORY_LOG_COLUMNS)

    sinogram, volume_shape, geometry, proj_parser = load_scan(args)
    voxel_spacing_zyx_mm = reconstruction_voxel_spacing_mm(geometry)
    recon, stats = run_sirt(
        sinogram, geometry, proj_parser,
        iterations=args.iterations, gpu_id=args.gpu_id, initial_value=args.initial_value,
        min_constraint=args.min_constraint, max_constraint=args.max_constraint,
        gpu_memory_log_path=gpu_memory_log_path,
        gpu_memory_sample_interval_seconds=args.gpu_memory_sample_interval_seconds,
        algorithm=args.algorithm,
        apply_ffs=not args.no_ffs,
        padded=not args.image_grid,
        check_every=args.check_every,
    )
    if tuple(recon.shape) != tuple(volume_shape):
        raise RuntimeError(f"Reconstruction shape {recon.shape} differs from requested shape {volume_shape}")
    recon = _postprocess(recon, geometry, args)
    reconstruction_path = save_reconstruction(recon, output_dir, args, prefix=args.algorithm)

    gpu_memory_samples, gpu_memory_peak_mib = _gpu_memory_log_stats(gpu_memory_log_path)
    summary = {
        "algorithm": f"diffct {args.algorithm.upper()}",
        "note": f"Helical {args.algorithm.upper()} reconstruction using shared KatNet geometry",
        "projection_folder": str(args.proj_folder),
        "image_folder": str(args.img_folder) if args.img_folder else None,
        "reconstruction_output": str(reconstruction_path),
        "output_format": "dicom" if args.save_dicom else "tiff",
        "shape": list(recon.shape),
        "voxel_spacing_mm_zyx": list(voxel_spacing_zyx_mm),
        "hu_calibration": not args.no_hu_calibration,
        "gpu_id": int(args.gpu_id),
        "gpu_memory_log": str(gpu_memory_log_path) if gpu_memory_log_path is not None and gpu_memory_samples > 0 else None,
        "gpu_memory_scope": "device-wide" if gpu_memory_samples > 0 else None,
        "gpu_memory_samples": gpu_memory_samples,
        "gpu_memory_peak_mib": gpu_memory_peak_mib,
        "detector_mode": getattr(geometry, "detector_mode", None),
        "initial_value": float(args.initial_value),
        "min_constraint": args.min_constraint,
        "max_constraint": args.max_constraint,
        "projection_downsample_factor": int(args.projection_downsample_factor),
        "detector_rows": int(geometry.detector_rows),
        "detector_cols": int(geometry.detector_cols),
        "manufacturer": geometry.manufacturer,
        "projections_per_2pi": int(geometry.projections_per_2pi),
        "angles_count": int(geometry.angles_count),
        **stats,
    }
    with (output_dir / "sirt_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    logger.info("Saved reconstruction outputs to %s", output_dir)
    return output_dir


def add_scan_arguments(parser: argparse.ArgumentParser, default_output_dir: str) -> None:
    """Scan, image grid, GPU and output arguments shared by the diffct reconstructions."""
    parser.add_argument("--proj-folder", required=True, help="Folder containing projection .dcm files")
    parser.add_argument(
        "--img-folder",
        default=None,
        help="Optional image DICOM folder used only for reconstruction volume metadata",
    )
    parser.add_argument("--output-dir", default=default_output_dir)
    parser.add_argument("--output-subfolder", default="dicom")
    parser.add_argument("--gpu-id", type=int, default=0)
    ffs_group = parser.add_mutually_exclusive_group()
    ffs_group.add_argument(
        "--ffs",
        dest="no_ffs",
        action="store_false",
        help="Apply per-view flying focal spot shifts (default)",
    )
    ffs_group.add_argument(
        "--no-ffs",
        dest="no_ffs",
        action="store_true",
        help="Ignore flying focal spot shifts (legacy nominal geometry)",
    )
    parser.set_defaults(no_ffs=False)
    parser.add_argument("--image-grid", action="store_true", help="Use only the image-sized solver volume (legacy recon_sirt grid)")
    parser.add_argument(
        "--gpu-memory-sample-interval-seconds",
        type=float,
        default=1.0,
        help="Sampling interval for the device-wide gpu_memory.csv log (default: 1.0)",
    )
    parser.add_argument(
        "--no-gpu-memory-monitor",
        action="store_true",
        help="Disable dynamic nvidia-smi GPU memory sampling",
    )
    parser.add_argument(
        "--projection-downsample-factor",
        type=int,
        default=1,
        help="Load every Nth projection while keeping geometry consistent",
    )
    parser.add_argument(
        "--image-shape",
        nargs=3,
        type=int,
        default=None,
        metavar=("SLICES", "ROWS", "COLS"),
        help="Required when --img-folder is not given",
    )
    parser.add_argument(
        "--image-position-first",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument(
        "--image-position-last",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument(
        "--pixel-spacing",
        nargs=2,
        type=float,
        default=None,
        metavar=("ROW_MM", "COL_MM"),
    )
    parser.add_argument(
        "--z-pixel-spacing", type=float, default=None, metavar="Z_MM"
    )
    parser.add_argument("--table-height", type=float, default=None)
    parser.add_argument(
        "--reconstruction-target-center",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument("--no-hu-calibration", action="store_true")
    parser.add_argument(
        "--save-dicom",
        action="store_true",
        help="Save reconstructed DICOM slices instead of the default output-dir/reconstruction.tiff volume",
    )
    parser.add_argument(
        "--dicom-window",
        nargs=2,
        type=float,
        default=(-500, 500),
        metavar=("LOW", "HIGH"),
        help="Optional DICOM default display window, e.g. --dicom-window -110 190",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone diffct SIRT or CGLS reconstruction from projection DICOMs using shared KatNet geometry"
    )
    parser.add_argument("--algorithm", choices=("sirt", "cgls"), default="sirt",
                        help="diffct solver (default: sirt); cgls ignores the min/max constraints")
    add_scan_arguments(parser, "outputs/sirt_recon")
    parser.add_argument("--iterations", type=int, default=50, help="Number of solver iterations")
    parser.add_argument("--check-every", type=int, default=20,
                        help="Normal-equation residual interval; 1 logs every iteration (extra forward/adjoint pair)")
    parser.add_argument(
        "--initial-value",
        type=float,
        default=0.0,
        help="Constant initial attenuation value for the iterative volume",
    )
    parser.add_argument(
        "--min-constraint",
        type=float,
        default=0.0,
        help="Minimum reconstructed attenuation value",
    )
    parser.add_argument(
        "--max-constraint",
        type=float,
        default=None,
        help="Optional maximum reconstructed attenuation value",
    )
    add_logging_arguments(parser)
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def main() -> None:
    args = parse_args()
    log_path = configure_logging_from_args(args, default_log_file=Path(args.output_dir) / "katnet.log")
    if log_path is not None:
        logger.info("Diagnostic log: %s", log_path)
    sirt_recon(args)


if __name__ == "__main__":
    main()
