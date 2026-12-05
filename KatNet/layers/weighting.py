"""Rebinning index map and Tam-Danielsson mask wrappers.

Delegates all math to ``katnet_diffct.plan``; optional Plotly HTML plotting is
imported lazily only when ``save_plot=True``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from .. import utils
from .._kernel import ensure_kernel_importable

ensure_kernel_importable()

from katnet_diffct.plan import build_td_mask, build_wk_index_map


def _build_wk_index_map(
    detector_mode: str,
    col_coords: np.ndarray,
    psi_list: np.ndarray,
    sdd: float,
    sod: float,
    pitch_per_turn_orig: float,
    detector_psize_w: float,
    detector_rows: int,
    detector_cols: int,
    detector_rows_center: float | None = None,
    save_plot: bool = True,
    dtype: torch.dtype = torch.float32,
    wk_index_map_output_path: Optional[str] = None,
    *,
    row_coords: np.ndarray | torch.Tensor | None = None,
    clamp: bool = False,
) -> torch.Tensor:
    wk_index_map = build_wk_index_map(
        detector_mode=detector_mode,
        col_coords=col_coords,
        psi_list=psi_list,
        sdd=sdd,
        sod=sod,
        pitch_per_turn_orig=pitch_per_turn_orig,
        detector_psize_w=detector_psize_w,
        detector_rows=detector_rows,
        detector_cols=detector_cols,
        row_coords=row_coords,
        detector_rows_center=detector_rows_center,
        clamp=clamp,
        dtype=dtype,
    )
    if save_plot:
        wk_np = wk_index_map.detach().cpu().numpy()
        utils.plot_wk_index_map_curves_plotly(
            wk_np, detector_cols, detector_rows, wk_index_map_output_path
        )
    return wk_index_map


def _build_td_mask(
    detector_mode: str,
    col_coords: np.ndarray,
    row_coords: np.ndarray,
    td_smoothing: float,
    sdd: float,
    sod: float,
    pitch_per_turn_orig: float,
    detector_psize_w: float,
    save_plot: bool = True,
    dtype: torch.dtype = torch.float32,
    td_mask_path: Optional[str] = None,
) -> torch.Tensor:
    mask = build_td_mask(
        detector_mode=detector_mode,
        col_coords=col_coords,
        row_coords=row_coords,
        td_smoothing=td_smoothing,
        sdd=sdd,
        sod=sod,
        pitch_per_turn_orig=pitch_per_turn_orig,
        detector_psize_w=detector_psize_w,
        dtype=dtype,
    )
    if save_plot:
        import plotly.graph_objects as go

        fig = go.Figure(
            data=go.Heatmap(
                z=mask.detach().cpu().numpy(),
                colorscale="Viridis",
                colorbar=dict(title="TD Weight"),
            )
        )
        fig.update_layout(
            title="TD Weighting Mask",
            xaxis_title="Detector Column (u)",
            yaxis_title="Detector Row (w)",
        )
        fig.write_html(td_mask_path)
    return mask


__all__ = ["_build_wk_index_map", "_build_td_mask"]
