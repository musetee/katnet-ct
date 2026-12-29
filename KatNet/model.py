"""End-to-end PyTorch module for Katsevich reconstruction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from .katnet_main import _katsevich_reconstruct_pipeline_impl
from .layers import (
    CF345MergedModule,
    DifferentiableCF1Curve,
    KatsevichBackprojectionGPU,
)


class KatNet(nn.Module):
    """Compose CF1, CF3–CF6, and backprojection as one PyTorch network."""

    def __init__(
        self,
        *,
        filter_name: str = "none",
        cf5_col_chunk: int = 128,
        backproject_lambda_chunk_size: int = 4,
        lambda_range_method: str = "pi_line",
        dtype: torch.dtype = torch.float32,
        learnable_hilbert_window: nn.Module | None = None,
        cf1_module: nn.Module | None = None,
        accelerated: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(accelerated, bool):
            raise TypeError("accelerated must be true or false")
        self.filter_name = str(filter_name)
        self.dtype = dtype
        self.accelerated = accelerated
        self.cf1 = (
            DifferentiableCF1Curve() if cf1_module is None else cf1_module
        )
        self.cf345 = CF345MergedModule(
            filter_name=self.filter_name,
            cf5_col_chunk=int(cf5_col_chunk),
            dtype=dtype,
            learnable_hilbert_window=learnable_hilbert_window,
        )
        self.backprojection = KatsevichBackprojectionGPU(
            backproject_lambda_chunk_size=int(backproject_lambda_chunk_size),
            lambda_range_method=str(lambda_range_method),
            accelerated=accelerated,
        )

    def forward(
        self,
        sinogram: torch.Tensor,
        geometry: Any,
        *,
        recon_num: int | None = None,
        device: torch.device | str | None = None,
        hu_calibration: bool = True,
        z_chunk_size: int = 1,
        cf_batch_size: int = 256,
        stream_filtering: bool = True,
        save_rebin_map: bool = False,
        save_timing_log: bool = False,
        out_dir: str | Path = ".",
        accelerated: bool | None = None,
    ) -> torch.Tensor:
        """Return a ``(z, y, x)`` reconstruction while preserving autograd."""
        default_accelerated = bool(getattr(self, "accelerated", False))
        use_accelerated = default_accelerated if accelerated is None else accelerated
        if not isinstance(use_accelerated, bool):
            raise TypeError("accelerated must be true or false")
        return _katsevich_reconstruct_pipeline_impl(
            sinogram=sinogram,
            geometry=geometry,
            recon_num=recon_num,
            device=sinogram.device if device is None else device,
            dtype=self.dtype,
            cf1_module=self.cf1,
            cf345_module=self.cf345,
            backprojection_module=self.backprojection,
            hu_calibration=hu_calibration,
            save_dicom_slices=False,
            dicom_output_folder=None,
            z_chunk_size=int(z_chunk_size),
            cf_batch_size=int(cf_batch_size),
            out_dir=out_dir,
            save_rebin_map=bool(save_rebin_map),
            stream_filtering=bool(stream_filtering),
            save_timing_log=bool(save_timing_log),
            accelerated=use_accelerated,
            accelerated_override=use_accelerated if accelerated is not None else None,
        )
