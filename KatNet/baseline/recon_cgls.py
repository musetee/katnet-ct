r"""diffct CGLS reconstruction with the calibrated KatNet geometry, on one or many GPUs.

The scan geometry is the one Katsevich and ``recon_sirt`` use: the scanner
card with its calibration CSV (detector centre, image-grid offsets, table
feed). CGLS solves ``min ||A x - b||`` without constraints or regularisation.

The solver grid covers every voxel that a measured ray crosses: the scanner
field of view in-plane, and the source helix plus the cone along z. On the
image grid alone, attenuation outside the grid is inconsistent with every
volume, and the least-squares solution moves it into the edges of the image.
The image grid is cut out of the solver grid at the end.

CGLS stops when the relative normal-equation residual
``||A^T (b - A x)|| / ||A^T b||`` is at most ``--tolerance``. It is computed
from an explicit projection every ``--check-every`` iterations. The run also
stops at ``--max-iterations`` or after ``--time-limit`` minutes. Every run
saves the solver volume, and ``--resume`` continues from it (CGLS restarts from
that volume), e.g. after a time limit or with a smaller tolerance.

One GPU:

python -m KatNet.baseline.recon_cgls `
  --proj-folder path/to/projection_dicoms `
  --img-folder path/to/image_dicoms `
  --output-dir outputs/cgls

Several GPUs or nodes, one process per GPU. The views are split across the
processes; every process holds the whole volume. Rank 0 reads the DICOMs and
writes the outputs:

torchrun --nnodes 4 --nproc-per-node 4 --node-rank $NODE_RANK `
  --master-addr $MASTER_ADDR --master-port 29500 `
  -m KatNet.baseline.recon_cgls --proj-folder ... --img-folder ... --output-dir outputs/cgls
"""

from __future__ import annotations
import argparse
import csv
import json
import logging
import math
import os
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.distributed as dist

from KatNet.baseline.recon_sirt import (
    GPU_MEMORY_LOG_COLUMNS,
    _gpu_memory_log_stats,
    _NvidiaSmiMemoryMonitor,
    _postprocess,
    add_scan_arguments,
    add_projector_argument,
    cli_projector,
    build_projector,
    load_scan,
    reconstruction_voxel_spacing_mm,
    resample_to_slices,
    save_reconstruction,
    solver_grid,
    validate_projector,
)
from KatNet.logging_utils import add_logging_arguments, configure_logging, configure_logging_from_args

logger = logging.getLogger(__spec__.name if __spec__ is not None else __name__)

STATE_VOLUME = "cgls_state.npy"
STATE_FILE = "cgls_state.json"


def _start_processes(gpu_id: int) -> tuple[torch.device, int, int]:
    """CUDA device, rank and world size; one NCCL process group per GPU under torchrun."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        device = torch.device("cuda", gpu_id)
        torch.cuda.set_device(device)
        return device, 0, 1
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    # Rank 0 reads the DICOMs while the others wait in the first broadcast.
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=30))
    return device, dist.get_rank(), world_size


def _load_and_share(args: argparse.Namespace, rank: int, device: torch.device):
    """Rank 0 reads the scan; every rank gets the geometry and the (views, cols, rows) sinogram on its GPU."""
    if rank == 0:
        sinogram, _, geometry, proj_parser = load_scan(args)
        detector = SimpleNamespace(du=float(proj_parser.du), dv=float(proj_parser.dv),
                                   **{name: getattr(proj_parser, name) for name in ("dangles", "dz", "drho")
                                      if hasattr(proj_parser, name)})
        shared = [geometry, detector, sinogram.shape]
    else:
        shared = [None, None, None]
    if dist.is_initialized():
        dist.broadcast_object_list(shared, src=0, device=device)
    geometry, detector, (views, rows, cols) = shared
    measured = torch.empty((views, cols, rows), dtype=torch.float32, device=device)
    if rank == 0:
        measured.copy_(torch.from_numpy(np.ascontiguousarray(sinogram.transpose(0, 2, 1))))
        del sinogram
    if dist.is_initialized():
        dist.broadcast(measured, src=0)
    return measured, geometry, detector


def _norm(tensor: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(tensor))


def _restore_checkpoint(output_dir: Path, x0: torch.Tensor, rank: int, projector: str = "diffct") -> dict:
    """Read the checkpoint on rank 0 and share its state or failure with every rank."""
    shared = [None, None]
    if rank == 0:
        path = output_dir / STATE_FILE
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if (not isinstance(record, dict)
                    or type(record.get("iterations")) is not int or record["iterations"] < 0
                    or not all(isinstance(record.get(key), list)
                               for key in ("relative_residual", "relative_update", "seconds", "normal_residual"))):
                raise ValueError("Invalid iteration history")
            # Checkpoints predating backend selection always used diffct.
            if record.get("backend", record.get("projector", "diffct")) != projector:
                raise ValueError("Cannot resume CGLS with a different projector")
            path = output_dir / STATE_VOLUME
            with path.open("rb") as stream:
                saved = np.load(stream, allow_pickle=False)
                if not isinstance(saved, np.ndarray) or saved.dtype != np.float32:
                    raise ValueError("Expected a float32 array")
            if saved.shape != tuple(x0.shape):
                raise ValueError(f"Saved solver volume has shape {saved.shape}; the grid is {tuple(x0.shape)}")
            x0.copy_(torch.from_numpy(saved))
            shared[0] = record
        except Exception as exc:
            shared[1] = f"Could not resume CGLS from {path}: {exc}"

    distributed = dist.is_initialized()
    if distributed:
        dist.broadcast_object_list(shared, src=0, device=x0.device)
    record, error = shared
    if error is not None:
        raise RuntimeError(error)
    if distributed:
        dist.broadcast(x0, src=0)
    return record


def run_cgls(measured: torch.Tensor, geometry: SimpleNamespace, detector: SimpleNamespace, device: torch.device,
             args: argparse.Namespace, output_dir: Path, rank: int, deadline: float) -> tuple[torch.Tensor, dict]:
    """Run CGLS on the solver grid; return the solver volume and the convergence record."""
    projector = getattr(args, "projector", "diffct")
    validate_projector(projector)
    distributed = dist.is_initialized()
    grid = solver_grid(geometry) if not args.image_grid else solver_grid(geometry, padded=False)
    x0 = torch.zeros(grid.shape, dtype=torch.float32, device=device)
    if args.resume:
        record = _restore_checkpoint(output_dir, x0, rank, projector)
        logger.info("Resuming CGLS from iteration %d", record["iterations"])
    else:
        record = dict(iterations=0, relative_residual=[], relative_update=[], seconds=[], normal_residual=[])

    record["backend"] = projector
    from diffct import cgls

    start = time.perf_counter()
    options = dict(distributed=True, partition="views") if distributed else {}
    operator = build_projector(geometry, detector, grid.shape, grid.step, grid.center, device,
                               apply_ffs=not args.no_ffs, projector=projector, **options)
    views = measured.shape[0]
    measured = measured[operator.view_slice].contiguous() if distributed else measured
    logger.info(f"{projector} projector: %d views on %d GPU(s), detector %s, solver volume %s at %.4f mm "
                "(field of view radius %.1f mm, padding z/y/x %s), built in %.1f s",
                views, dist.get_world_size() if distributed else 1, operator.detector_shape, grid.shape,
                grid.step, grid.field_of_view_radius, grid.padding_zyx, time.perf_counter() - start)

    measured_squared = torch.linalg.vector_norm(measured, dtype=torch.float64).square()
    if distributed:
        dist.all_reduce(measured_squared)
    measured_norm = math.sqrt(float(measured_squared))
    backprojected_norm = _norm(operator.backproject(measured))

    def normal_residual(volume: torch.Tensor) -> float:
        return _norm(operator.backproject(measured - operator.project(volume))) / backprojected_norm

    state_path = output_dir / STATE_FILE
    completed_before = int(record["iterations"])
    record["normal_residual"].append([completed_before, normal_residual(x0)])
    remaining = int(args.max_iterations) - completed_before
    stop = {}

    previous = x0.clone()
    save_at = set(args.save_iterations or ())
    last = [time.perf_counter()]

    def progress(iteration, residual, volume):
        total = completed_before + iteration
        previous.sub_(volume)
        update = _norm(previous) / max(_norm(volume), 1.0e-30)
        previous.copy_(volume)
        now = time.perf_counter()
        seconds, last[0] = now - last[0], now
        record["relative_residual"].append(residual / measured_norm)
        record["relative_update"].append(update)
        record["seconds"].append(seconds)
        logger.info("CGLS iteration %d: relative residual %.6g, relative update %.3g, %.2f s/it",
                    total, residual / measured_norm, update, seconds)
        if rank == 0 and total in save_at:
            # A failed write must not stop rank 0 alone: the other ranks are already in the next collective.
            try:
                from KatNet.io import save_tiff

                path = output_dir / "iterations" / f"reconstruction_{total:05d}.tiff"
                path.parent.mkdir(parents=True, exist_ok=True)
                save_tiff(path, image_volume(volume, grid, geometry, args))
            except Exception:
                logger.exception("Could not save the iteration %d volume", total)
        if iteration % args.check_every and iteration != remaining:
            return None
        eta = normal_residual(volume)
        record["normal_residual"].append([total, eta])
        out_of_time = torch.tensor(float(time.perf_counter() > deadline), device=device)
        if distributed:
            dist.all_reduce(out_of_time, op=dist.ReduceOp.MAX)
        logger.info("CGLS iteration %d: relative normal-equation residual %.4g (tolerance %.3g)",
                    total, eta, args.tolerance)
        if eta <= args.tolerance:
            stop["reason"] = "tolerance"
            return False
        if out_of_time:
            stop["reason"] = "time limit"
            return False
        return None

    start = time.perf_counter()
    result = cgls(operator, measured, max(remaining, 0), x0=x0, rtol=0.0, callback=progress)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    record["iterations"] = completed_before + int(result.iterations)
    if record["normal_residual"][-1][0] != record["iterations"]:  # diffct stopped between checks
        record["normal_residual"].append([record["iterations"], normal_residual(result.volume)])
    final = record["normal_residual"][-1]
    converged = final[0] == record["iterations"] and final[1] <= args.tolerance
    reason = stop.get("reason", result.reason)
    logger.info("diffct CGLS: %d iterations (%d in this run, %.1f s), stopped by %s; relative "
                "normal-equation residual %.4g, relative residual %.6g", record["iterations"],
                result.iterations, elapsed, reason, final[1],
                float(result.residual_history[-1]) / measured_norm)

    if rank == 0:
        np.save(output_dir / STATE_VOLUME, result.volume.cpu().numpy())
        state_path.write_text(json.dumps(record), encoding="utf-8")
        logger.info("Saved the solver volume; --resume continues from it")
    stats = dict(
        backend=projector,
        converged=bool(converged), stop_reason=reason, tolerance=float(args.tolerance),
        iterations=record["iterations"], iterations_this_run=int(result.iterations), seconds_this_run=elapsed,
        relative_normal_residual=final[1], relative_residual=float(result.residual_history[-1]) / measured_norm,
        ffs_enabled=not args.no_ffs, padded_solver_grid=not args.image_grid,
        world_size=dist.get_world_size() if distributed else 1, solver_volume_shape=list(grid.shape),
        solver_voxel_mm=grid.step, solver_padding_zyx=grid.padding_zyx,
        field_of_view_radius_mm=grid.field_of_view_radius, history=record,
    )
    return result.volume, stats


def image_volume(volume: torch.Tensor, grid: SimpleNamespace, geometry: SimpleNamespace,
                 args: argparse.Namespace) -> np.ndarray:
    """The image grid cut out of a solver volume, in HU unless --no-hu-calibration."""
    image = volume[:, grid.image_y, grid.image_x]
    image = resample_to_slices(image, grid.z_start, grid.step, np.asarray(geometry.z_coord, dtype=np.float64))
    return _postprocess(image.cpu().numpy().astype(np.float32, copy=False), geometry, args)


def cgls_recon(args: argparse.Namespace, process_start: float) -> Path:
    """Run the CGLS reconstruction and save outputs (rank 0)."""
    projector = cli_projector(args)
    if args.max_iterations <= 0:
        raise ValueError("--max-iterations must be positive")
    if not args.tolerance > 0.0:
        raise ValueError("--tolerance must be positive")
    if args.check_every <= 0:
        raise ValueError("--check-every must be positive")
    if args.projection_downsample_factor <= 0:
        raise ValueError("--projection-downsample-factor must be positive")
    if args.gpu_id < 0:
        raise ValueError("--gpu-id must be nonnegative")
    deadline = math.inf if args.time_limit is None else process_start + 60.0 * args.time_limit

    device, rank, world_size = _start_processes(args.gpu_id)
    output_dir = Path(args.output_dir)
    gpu_memory_log_path = None
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        if not args.no_gpu_memory_monitor:
            gpu_memory_log_path = output_dir / "gpu_memory.csv"
            with gpu_memory_log_path.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(GPU_MEMORY_LOG_COLUMNS)
    measured, geometry, detector = _load_and_share(args, rank, device)

    memory_monitor = _NvidiaSmiMemoryMonitor(gpu_memory_log_path, device.index,
                                             args.gpu_memory_sample_interval_seconds)
    memory_monitor.start()
    try:
        volume, stats = run_cgls(measured, geometry, detector, device, args, output_dir, rank, deadline)
    finally:
        memory_monitor.stop()

    if rank == 0:
        grid = solver_grid(geometry, padded=not args.image_grid)
        recon = image_volume(volume, grid, geometry, args)
        reconstruction_path = save_reconstruction(recon, output_dir, args, prefix="cgls")
        gpu_memory_samples, gpu_memory_peak_mib = _gpu_memory_log_stats(gpu_memory_log_path)
        calibration = geometry.calibration
        summary = {
            "algorithm": f"{projector} CGLS",
            "note": "Helical CGLS reconstruction using the calibrated KatNet geometry",
            "projection_folder": str(args.proj_folder),
            "image_folder": str(args.img_folder) if args.img_folder else None,
            "reconstruction_output": str(reconstruction_path),
            "output_format": "dicom" if args.save_dicom else "tiff",
            "shape": list(recon.shape),
            "voxel_spacing_mm_zyx": list(reconstruction_voxel_spacing_mm(geometry)),
            "hu_calibration": not args.no_hu_calibration,
            "scanner": geometry.scanner,
            "calibration_source": calibration.source,
            "calibration": {name: getattr(calibration, name) for name in calibration.__dataclass_fields__
                            if name != "source"},
            "detector_cols_center": float(geometry.detector_cols_center),
            "gpu_memory_log": str(gpu_memory_log_path) if gpu_memory_samples > 0 else None,
            "gpu_memory_peak_mib_rank0": gpu_memory_peak_mib,
            "projection_downsample_factor": int(args.projection_downsample_factor),
            "detector_rows": int(geometry.detector_rows),
            "detector_cols": int(geometry.detector_cols),
            "manufacturer": geometry.manufacturer,
            "projections_per_2pi": int(geometry.projections_per_2pi),
            "angles_count": int(geometry.angles_count),
            **stats,
        }
        with (output_dir / "cgls_summary.json").open("w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2)
        logger.info("Saved reconstruction outputs to %s", output_dir)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="diffct CGLS reconstruction from projection DICOMs with the calibrated KatNet geometry; "
                    "runs on one GPU or, with diffct under torchrun, on several GPUs and nodes"
    )
    add_scan_arguments(parser, "outputs/cgls_recon")
    add_projector_argument(parser)
    parser.add_argument("--max-iterations", type=int, default=3000,
                        help="Iteration limit, counting iterations of resumed runs (default: 3000)")
    parser.add_argument("--tolerance", type=float, default=1.0e-4,
                        help="Stop when ||A^T (b - A x)|| / ||A^T b|| is at most this value (default: 1e-4)")
    parser.add_argument("--check-every", type=int, default=20,
                        help="Iterations between normal-equation residual checks (default: 20)")
    parser.add_argument("--time-limit", type=float, default=None, metavar="MINUTES",
                        help="Stop at the first check after this many minutes from the start and save the "
                             "solver volume for --resume")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from the solver volume and history in --output-dir (both required)")
    parser.add_argument("--save-iterations", type=int, nargs="+", default=None, metavar="N",
                        help="Also save the image volume after these iterations to output-dir/iterations")
    add_logging_arguments(parser)
    return parser


def main() -> None:
    process_start = time.perf_counter()
    args = build_parser().parse_args()
    if int(os.environ.get("RANK", "0")) == 0:
        log_path = configure_logging_from_args(args, default_log_file=Path(args.output_dir) / "katnet.log")
        if log_path is not None:
            logger.info("Diagnostic log: %s", log_path)
    else:
        configure_logging(console_level="WARNING")
    try:
        cgls_recon(args, process_start)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
