"""Public functional API for differentiable Katsevich reconstruction."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)

# Work around duplicate OpenMP runtime initialization on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from tqdm import tqdm

from .core.filtering import SlidingFilteredCache
from .core.plan import KatsevichPlan, as_1d_tensor
from .io import _save_slice_dicom
from .layers.backprojection import KatsevichBackprojectionGPU
from .layers.cf1 import DifferentiableCF1Curve, DifferentiableCF1Flat
from .layers.cf345 import CF345MergedModule
from .layers.weighting import _build_td_mask, _build_wk_index_map
from .logging_utils import is_console_logging_enabled

logger = logging.getLogger(__name__)


def _sync_if_cuda(device) -> None:
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _append_timing_log(out_dir, lines) -> None:
    timing_path = Path(out_dir) / "katsevich_timing.log"
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    with timing_path.open("a", encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")


def katsevich_reconstruct_pipeline(
    sinogram,
    geometry,
    recon_num=None,
    device=None,
    dtype=torch.float32,
    cf1_module: DifferentiableCF1Curve | DifferentiableCF1Flat | None = None,
    cf345_module: CF345MergedModule | None = None,
    backprojection_module: KatsevichBackprojectionGPU | None = None,
    hu_calibration=True,
    save_dicom_slices=False,
    dicom_output_folder=None,
    dicom_prefix="recon",
    z_chunk_size=1,
    cf_batch_size=256,
    out_dir=".",
    save_rebin_map=False,
    stream_filtering=True,
    save_timing_log=False,
    filter_name="none",
    cf5_col_chunk=128,
    backproject_lambda_chunk_size=4,
    lambda_range_method="pi_line",
    interp_mode="bilinear",
    accelerated=False,
) -> torch.Tensor:
    """Reconstruct a ``(z, y, x)`` volume with optional caller-supplied PyTorch layers."""
    if not isinstance(accelerated, bool):
        raise TypeError("accelerated must be true or false")
    return _katsevich_reconstruct_pipeline_impl(
        sinogram=sinogram,
        geometry=geometry,
        recon_num=recon_num,
        device=device,
        dtype=dtype,
        cf1_module=cf1_module,
        cf345_module=cf345_module,
        backprojection_module=backprojection_module,
        hu_calibration=hu_calibration,
        save_dicom_slices=save_dicom_slices,
        dicom_output_folder=dicom_output_folder,
        dicom_prefix=dicom_prefix,
        z_chunk_size=z_chunk_size,
        cf_batch_size=cf_batch_size,
        out_dir=out_dir,
        save_rebin_map=save_rebin_map,
        stream_filtering=stream_filtering,
        save_timing_log=save_timing_log,
        filter_name=filter_name,
        cf5_col_chunk=cf5_col_chunk,
        backproject_lambda_chunk_size=backproject_lambda_chunk_size,
        lambda_range_method=lambda_range_method,
        interp_mode=interp_mode,
        accelerated=accelerated,
        accelerated_override=True if accelerated else None,
    )


def _katsevich_reconstruct_pipeline_impl(
    sinogram,
    geometry,
    recon_num=None,
    device=None,
    dtype=torch.float32,
    cf1_module: DifferentiableCF1Curve | DifferentiableCF1Flat | None = None,
    cf345_module: CF345MergedModule | None = None,
    backprojection_module: KatsevichBackprojectionGPU | None = None,
    hu_calibration=True,
    save_dicom_slices=False,
    dicom_output_folder=None,
    dicom_prefix="recon",
    z_chunk_size=1,
    cf_batch_size=256,
    out_dir=".",
    save_rebin_map=False,
    stream_filtering=True,
    save_timing_log=False,
    filter_name="none",
    cf5_col_chunk=128,
    backproject_lambda_chunk_size=4,
    lambda_range_method="pi_line",
    interp_mode="bilinear",
    accelerated=False,
    accelerated_override: bool | None = None,
) -> torch.Tensor:
    if not isinstance(stream_filtering, bool):
        raise TypeError("stream_filtering must be true or false")
    if not isinstance(accelerated, bool):
        raise TypeError("accelerated must be true or false")
    if accelerated_override is not None and not isinstance(accelerated_override, bool):
        raise TypeError("accelerated must be true or false")
    dev = torch.device(sinogram.device if device is None else device)
    out_dtype = sinogram.dtype if dtype is None else dtype
    recon_num = int(len(geometry.z_coord)) if recon_num is None else int(recon_num)
    if recon_num <= 0:
        raise ValueError(f"recon_num must be positive, got {recon_num}")

    detector_mode = str(geometry.detector_mode)
    if cf1_module is None:
        if detector_mode == "flat":
            cf1_module = DifferentiableCF1Flat(
                detector_cols=int(geometry.detector_cols),
                detector_rows=int(geometry.detector_rows),
                sdd=float(geometry.sdd),
                delta_s=float(geometry.delta_s),
                detector_psize_u=float(geometry.detector_psize_u),
                detector_psize_w=float(geometry.detector_psize_w),
                col_coords=geometry.col_coords,
                row_coords=geometry.row_coords,
            ).to(dev)
        else:
            cf1_module = DifferentiableCF1Curve().to(dev)
    if cf345_module is None:
        cf345_module = CF345MergedModule(
            filter_name=str(filter_name),
            cf5_col_chunk=int(cf5_col_chunk),
            dtype=out_dtype,
            interp_mode=str(interp_mode),
        ).to(dev)
    if backprojection_module is None:
        backprojection_module = KatsevichBackprojectionGPU(
            backproject_lambda_chunk_size=int(backproject_lambda_chunk_size),
            lambda_range_method=str(lambda_range_method),
            interp_mode=str(interp_mode),
            accelerated=accelerated,
        ).to(dev)

    _sync_if_cuda(dev)
    total_start_time = time.perf_counter()
    stage_times: dict[str, float] = {}

    stage_start_time = time.perf_counter()
    effective_window = (
        cf345_module.learnable_hilbert_window
        if getattr(cf345_module, "learnable_hilbert_window", None) is not None
        else getattr(cf345_module, "filter_name", str(filter_name))
    )
    effective_method = getattr(backprojection_module, "lambda_range_method", str(lambda_range_method))
    plan = KatsevichPlan.from_geometry(
        detector_mode=detector_mode,
        col_coords=geometry.col_coords,
        row_coords=geometry.row_coords,
        detector_psize_u=float(geometry.detector_psize_u),
        detector_psize_w=float(geometry.detector_psize_w),
        sod=float(geometry.sod),
        sdd=float(geometry.sdd),
        pitch_per_turn=float(geometry.pitch_per_turn_orig),
        psi_list=getattr(geometry, "psi_list", None),
        cf1_col_coords=getattr(geometry, "cf1_col_coords", None),
        cf1_row_coords=(
            None if detector_mode == "flat" else getattr(geometry, "cf1_row_coords", None)
        ),
        window=effective_window,
        td_smoothing=float(getattr(geometry, "td_smoothing", 0.6)),
        build_td=(effective_method == "td_window" or bool(save_rebin_map)),
        device=dev,
        dtype=out_dtype,
    )
    if save_rebin_map:
        _build_wk_index_map(
            detector_mode=detector_mode,
            col_coords=plan.cf1_col_coords.cpu().numpy(),
            psi_list=plan.psi_list.cpu().numpy(),
            sdd=plan.sdd,
            sod=plan.sod,
            pitch_per_turn_orig=plan.pitch_per_turn,
            detector_psize_w=plan.detector_psize_w,
            detector_rows=plan.detector_rows,
            detector_cols=plan.detector_cols,
            row_coords=plan.cf1_row_coords.cpu().numpy(),
            save_plot=True,
            wk_index_map_output_path=os.path.join(out_dir, "wk_index_map_plot.html"),
            dtype=out_dtype,
        )
        _build_td_mask(
            detector_mode=detector_mode,
            col_coords=plan.col_coords.cpu().numpy(),
            row_coords=plan.row_coords.cpu().numpy(),
            td_smoothing=float(getattr(geometry, "td_smoothing", 0.6)),
            sdd=plan.sdd,
            sod=plan.sod,
            pitch_per_turn_orig=plan.pitch_per_turn,
            detector_psize_w=plan.detector_psize_w,
            save_plot=True,
            td_mask_path=os.path.join(out_dir, "td_mask_plot.html"),
            dtype=out_dtype,
        )
    _sync_if_cuda(dev)
    stage_times["wk_index_map_and_td_mask_sec"] = time.perf_counter() - stage_start_time

    stage_start_time = time.perf_counter()
    use_plan_kwarg = (
        isinstance(cf345_module, CF345MergedModule)
        and type(cf345_module).forward is CF345MergedModule.forward
    )
    total_projs = int(geometry.total_projs)
    step_batch = max(1, int(cf_batch_size))

    def filter_projection_batch(batch_start: int, batch_end: int) -> torch.Tensor:
        input_end = min(batch_end + 1, total_projs)
        sino_slice = sinogram[batch_start:input_end]
        if isinstance(cf1_module, DifferentiableCF1Flat):
            g1 = cf1_module(sino_slice, compute_device=dev, cf1_output_on_cpu=False)
        else:
            g1 = cf1_module(
                sino_slice,
                delta_s=geometry.delta_s,
                detector_psize_u=geometry.detector_psize_u,
                row_coords=geometry.cf1_row_coords,
                sdd=geometry.sdd,
                compute_device=dev,
                cf1_output_on_cpu=False,
            )
        cf345_kwargs = {"plan": plan} if use_plan_kwarg else {}
        filtered_batch = cf345_module(
            g1,
            detector_mode=plan.detector_mode,
            detector_rows=plan.detector_rows,
            wk_index_map_cf3=plan.wk_index_map_cf3,
            col_coords_cf4=plan.cf1_col_coords,
            wk_index_map_cf5=plan.wk_index_map_cf5,
            col_coords_cf6=plan.col_coords,
            **cf345_kwargs,
        )
        return filtered_batch[: batch_end - batch_start]

    def filter_projection_range(start: int, end: int) -> torch.Tensor:
        pieces = []
        for batch_start in range(int(start), int(end), step_batch):
            batch_end = min(batch_start + step_batch, int(end))
            pieces.append(filter_projection_batch(batch_start, batch_end))
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)

    if stream_filtering:
        g_filtered_all = None
        g_filtered_provider = SlidingFilteredCache(filter_projection_range)
    else:
        pieces = []
        for batch_start in tqdm(
            range(0, total_projs, step_batch),
            desc="CF1-6 batches",
            disable=not is_console_logging_enabled("INFO"),
        ):
            batch_end = min(batch_start + step_batch, total_projs)
            pieces.append(filter_projection_batch(batch_start, batch_end))
        g_filtered_all = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
        g_filtered_provider = None

    _sync_if_cuda(dev)
    stage_times["cf_filtering_sec"] = time.perf_counter() - stage_start_time

    stage_start_time = time.perf_counter()
    x = as_1d_tensor(geometry.x_coord, device=dev, dtype=out_dtype)
    y = as_1d_tensor(geometry.y_coord, device=dev, dtype=out_dtype)
    z = as_1d_tensor(geometry.z_coord, device=dev, dtype=out_dtype)
    Nx, Ny, Nz = int(x.numel()), int(y.numel()), recon_num
    dx = float((x[1] - x[0]).item()) if Nx >= 2 else 1.0
    dy = float((y[1] - y[0]).item()) if Ny >= 2 else 1.0
    # torch.meshgrid(x, y, indexing="xy") has shape (Ny, Nx) = (H, W).
    x_grid, y_grid = torch.meshgrid(x, y, indexing="xy")
    x_vox = x_grid.view(1, 1, Ny, Nx)
    y_vox = y_grid.view(1, 1, Ny, Nx)
    _sync_if_cuda(dev)
    stage_times["reconstruct_geometry_sec"] = time.perf_counter() - stage_start_time

    stage_start_time = time.perf_counter()
    z_step = max(1, int(z_chunk_size))
    flip_x = bool(getattr(geometry, "flip_x_direction", False))
    chunk_outputs: list[torch.Tensor] = []

    can_pass_bp_accelerated = (
        isinstance(backprojection_module, KatsevichBackprojectionGPU)
        and type(backprojection_module).forward is KatsevichBackprojectionGPU.forward
    )
    use_bp_accelerated_kwarg = (
        accelerated_override is not None and can_pass_bp_accelerated
    )
    if (
        accelerated_override is not None
        and not can_pass_bp_accelerated
        and bool(getattr(backprojection_module, "accelerated", False)) != accelerated_override
    ):
        logger.info(
            "Custom backprojection_module overrides forward(); preserving the "
            "caller-supplied module without overriding accelerated=%s",
            accelerated_override,
        )

    for z_start in tqdm(
        range(0, Nz, z_step),
        desc="z chunks",
        disable=not is_console_logging_enabled("INFO"),
    ):
        z_end = min(z_start + z_step, Nz)
        z_chunk = z[z_start:z_end]
        bp_extra = (
            {"accelerated": accelerated_override} if use_bp_accelerated_kwarg else {}
        )
        f_chunk = backprojection_module(
            g_filtered=g_filtered_all,
            g_filtered_provider=g_filtered_provider,
            gantry_begin_z=geometry.gantry_begin_z,
            gantry_movements=geometry.gantry_movements,
            total_projs=total_projs,
            source_pos=geometry.source_pos,
            lambda_0=geometry.lambda_0,
            delta_s=geometry.delta_s,
            pitch_per_turn_orig=geometry.pitch_per_turn_orig,
            sod=geometry.sod,
            sdd=geometry.sdd,
            detector_mode=plan.detector_mode,
            detector_psize_u=plan.detector_psize_u,
            detector_psize_w=plan.detector_psize_w,
            detector_cols=plan.detector_cols,
            detector_rows=plan.detector_rows,
            col_coords=plan.col_coords,
            row_coords=plan.row_coords,
            x=x,
            y=y,
            z_chunk=z_chunk,
            x_vox=x_vox,
            y_vox=y_vox,
            Nx=Nx,
            Ny=Ny,
            dx=dx,
            dy=dy,
            td_mask=plan.td_mask,
            device=dev,
            **bp_extra,
        )
        if hu_calibration:
            f_chunk = 1000.0 * (f_chunk - geometry.hu_factor) / geometry.hu_factor
        chunk_outputs.append(f_chunk)

        if save_dicom_slices and dicom_output_folder is not None:
            chunk_np = f_chunk.detach().cpu().numpy()
            for local_idx in range(int(z_chunk.numel())):
                slice_yx = chunk_np[local_idx]
                if flip_x:
                    slice_yx = np.flip(slice_yx, axis=1).copy()
                _save_slice_dicom(
                    slice_xy=slice_yx,
                    index_1based=z_start + local_idx + 1,
                    output_folder=dicom_output_folder,
                    prefix=dicom_prefix,
                )

    _sync_if_cuda(dev)
    stage_times["backprojection_and_hu_sec"] = time.perf_counter() - stage_start_time

    stage_start_time = time.perf_counter()
    recon_hu = chunk_outputs[0] if len(chunk_outputs) == 1 else torch.cat(chunk_outputs, dim=0)
    if flip_x:
        recon_hu = torch.flip(recon_hu, dims=[2])
    recon_hu = recon_hu.contiguous()  # (z, y, x) = (D, H, W)
    _sync_if_cuda(dev)
    stage_times["final_permute_flip_sec"] = time.perf_counter() - stage_start_time

    total_elapsed_time = time.perf_counter() - total_start_time
    if save_timing_log:
        stage_lines = [
            "Katsevich reconstruction timing",
            time.strftime("timestamp: %Y-%m-%d %H:%M:%S"),
            f"output_dir: {out_dir}",
            f"total_sec: {total_elapsed_time:.6f}",
            f"total_min: {total_elapsed_time / 60.0:.6f}",
            f"device: {dev}",
            f"dtype: {out_dtype}",
            f"recon_num: {recon_num}",
            f"sinogram_shape: {tuple(sinogram.shape)}",
            f"volume_shape_zyx: {tuple(recon_hu.shape)}",
            f"cf_batch_size: {cf_batch_size}",
            f"z_chunk_size: {z_chunk_size}",
            f"stream_filtering: {stream_filtering}",
            *(f"{key}: {value:.6f}" for key, value in stage_times.items()),
            "",
        ]
        _append_timing_log(out_dir, stage_lines)
    logger.info(
        "Katsevich reconstruction time: %.3f seconds (%.3f minutes); timing log: %s",
        total_elapsed_time,
        total_elapsed_time / 60.0,
        Path(out_dir) / "katsevich_timing.log" if save_timing_log else "not saved",
    )
    return recon_hu
