"""Regression and compatibility tests for the thinned KatNet layer shell."""

from __future__ import annotations

import builtins
import importlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from KatNet.katnet_main import katsevich_reconstruct_pipeline
from KatNet.layers import (
    CF345MergedModule,
    DifferentiableCF1Curve,
    KatsevichBackprojectionGPU,
)
from KatNet.model import KatNet
from KatNet.train.cf1_learnable import LearnableCF1Derivative
from KatNet.train.learnable_hilbert_window import LearnableHilbertWindow
from KatNet import (
    cylindrical_surface,
    flat_surface,
    helical_trajectory,
    katsevich,
)


def _tiny_geometry_and_sino(mode: str = "curve", vol_shape=(6, 12, 16)):
    sod, sdd = 570.0, 1040.0
    u_cols, v_rows = 48, 8
    du_mm, dv_mm = 14.0, 12.0
    n_views, turns, pitch = 200, 2.0, 64.0
    D, H, W = vol_shape
    dz = dy = dx = 2.0

    angles = -np.pi * turns + np.arange(n_views) * (2.0 * np.pi * turns) / n_views
    delta_s = float(angles[1] - angles[0])
    z_src = pitch * angles / (2.0 * np.pi)
    traj = helical_trajectory(angles, z_src, sod=sod, sdd=sdd)

    # Analytic sphere at (x=+3, y=-2, z=+1)
    src = traj[0].numpy().astype(np.float64)
    tangent = np.stack([-np.sin(angles), np.cos(angles), np.zeros_like(angles)], axis=1)
    inward = np.stack([-np.cos(angles), -np.sin(angles), np.zeros_like(angles)], axis=1)
    vhat = np.stack([np.zeros_like(angles), np.zeros_like(angles), np.ones_like(angles)], axis=1)
    w_arr = (np.arange(v_rows) + 0.5 - v_rows / 2.0) * dv_mm
    if mode == "curve":
        du = du_mm / sdd
        col_coords = (np.arange(u_cols) + 0.5 - u_cols / 2.0) * du
        G, Wm = np.meshgrid(col_coords, w_arr, indexing="ij")
        pix = (
            src[:, None, None, :]
            + sdd * np.sin(G)[None, :, :, None] * tangent[:, None, None, :]
            + sdd * np.cos(G)[None, :, :, None] * inward[:, None, None, :]
            + Wm[None, :, :, None] * vhat[:, None, None, :]
        )
        surface = cylindrical_surface(sdd)
        alpha_m = du * u_cols / 2.0
    else:
        du = du_mm
        col_coords = (np.arange(u_cols) + 0.5 - u_cols / 2.0) * du
        Um, Wm = np.meshgrid(col_coords, w_arr, indexing="ij")
        pix = (
            src[:, None, None, :]
            + sdd * inward[:, None, None, :]
            + Um[None, :, :, None] * tangent[:, None, None, :]
            + Wm[None, :, :, None] * vhat[:, None, None, :]
        )
        surface = flat_surface()
        alpha_m = float(np.arctan((u_cols * du / 2.0) / sdd))

    ray = pix - src[:, None, None, :]
    ray = ray / np.linalg.norm(ray, axis=-1, keepdims=True)
    center = np.array([3.0, -2.0, 1.0])
    oc = src[:, None, None, :] - center
    b = np.sum(oc * ray, axis=-1)
    c = np.sum(oc * oc, axis=-1) - 6.0 ** 2
    disc = np.maximum(b * b - c, 0.0)
    sino_uv = (2.0 * 0.0192 * np.sqrt(disc)).astype(np.float32)

    M = int(0.5 * v_rows * (1.0 + (np.pi / 2.0 + alpha_m) * np.tan(alpha_m)))
    psi_list = (np.linspace(-np.pi / 2.0 - alpha_m, np.pi / 2.0 + alpha_m, 2 * M + 1)).astype(np.float32)
    geom = SimpleNamespace(
        detector_mode=mode,
        detector_cols=u_cols,
        detector_rows=v_rows,
        detector_rows_center=(v_rows + 1.0) / 2.0,
        detector_psize_u=np.float32(du),
        detector_psize_w=np.float32(dv_mm),
        col_coords=col_coords.astype(np.float32),
        row_coords=w_arr.astype(np.float32),
        cf1_col_coords=(col_coords + 0.5 * du).astype(np.float32),
        cf1_row_coords=(w_arr + (0.5 * dv_mm if mode == "flat" else 0.0)).astype(np.float32),
        psi_list=psi_list,
        sod=np.float32(sod),
        sdd=np.float32(sdd),
        pitch_per_turn_orig=np.float32(pitch),
        total_projs=n_views,
        delta_s=np.float32(delta_s),
        lambda_0=np.float32(angles[0]),
        source_pos=(np.arange(n_views) * delta_s).astype(np.float32),
        gantry_begin_z=np.float32(angles[0] * pitch / (2.0 * np.pi)),
        gantry_movements=(np.arange(n_views) * delta_s * pitch / (2.0 * np.pi)).astype(np.float32),
        x_coord=((np.arange(W) + 0.5 - W / 2.0) * dx).astype(np.float32),
        y_coord=((np.arange(H) + 0.5 - H / 2.0) * dy).astype(np.float32),
        z_coord=((np.arange(D) + 0.5 - D / 2.0) * dz).astype(np.float32),
        hu_factor=np.float32(0.0192),
        td_smoothing=np.float32(0.6),
        flip_x_direction=False,
    )
    return geom, traj, angles, surface, torch.from_numpy(sino_uv), (du_mm, dv_mm), (dz, dy, dx), pitch


def test_headless_import_without_plotly(monkeypatch):
    """KatNet core layers must import cleanly in headless environments without plotly."""
    real_import = builtins.__import__

    def block_plotly(name, *args, **kwargs):
        if name == "plotly" or name.startswith("plotly."):
            raise ModuleNotFoundError("plotly blocked by headless test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_plotly)
    for mod_name in ("KatNet.layers.weighting", "KatNet.layers.cf1", "KatNet.layers.cf345", "KatNet.layers.backprojection"):
        mod = importlib.reload(sys.modules[mod_name])
        assert mod is not None


def test_repo_root_import_not_shadowed_by_packaging_dir():
    """Importing KatNet from repo root without katnet_diffct/src on PYTHONPATH must succeed."""
    import os
    import subprocess
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from KatNet import KatNet, katsevich, helical_trajectory; import KatNet.core.plan; assert KatNet.core.plan.__file__",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"


@pytest.mark.parametrize("mode", ["curve", "flat"])
def test_katnet_non_square_exact_parity_with_katnet_diffct(mode: str):
    vol_shape = (6, 12, 16)
    geom, traj, angles, surface, sino_uv, det_sp, vox_sp, pitch = _tiny_geometry_and_sino(
        mode=mode, vol_shape=vol_shape
    )
    sino_rc = sino_uv.transpose(1, 2).contiguous()

    ref = katsevich(
        sino_uv, traj, vol_shape, angles=angles,
        detector_spacing=det_sp, voxel_spacing=vox_sp,
        detector_surface=surface, detector=mode, pitch=pitch,
        window="shepp-logan", z_chunk_size=2,
    )
    out = katsevich_reconstruct_pipeline(
        sino_rc, geom, device="cpu", dtype=torch.float32,
        hu_calibration=False, filter_name="shepp-logan",
        z_chunk_size=2, stream_filtering=True,
    )
    assert out.shape == vol_shape
    assert torch.allclose(out, ref, rtol=1e-4, atol=1e-6)


def test_katnet_stream_vs_full_filtering_parity():
    geom, _, _, _, sino_uv, _, _, _ = _tiny_geometry_and_sino("curve", (6, 10, 12))
    sino_rc = sino_uv.transpose(1, 2).contiguous()
    streamed = katsevich_reconstruct_pipeline(
        sino_rc, geom, device="cpu", hu_calibration=False,
        filter_name="shepp-logan", z_chunk_size=1, stream_filtering=True,
    )
    full = katsevich_reconstruct_pipeline(
        sino_rc, geom, device="cpu", hu_calibration=False,
        filter_name="shepp-logan", z_chunk_size=1, stream_filtering=False,
    )
    assert torch.allclose(streamed, full, rtol=1e-5, atol=1e-6)


def test_katnet_does_not_swallow_backprojection_errors():
    """BUG-5 regression: out-of-range z_coord must raise, never silently return zeros."""
    geom, _, _, _, sino_uv, _, _, _ = _tiny_geometry_and_sino("curve", (4, 8, 8))
    geom.z_coord = geom.z_coord + 5000.0
    with pytest.raises(ValueError, match="fewer than 2 views"):
        katsevich_reconstruct_pipeline(
            sino_uv.transpose(1, 2).contiguous(), geom,
            device="cpu", hu_calibration=False,
        )


def test_katnet_learnable_window_cf1_and_adapters_autograd():
    geom, _, _, _, sino_uv, _, _, _ = _tiny_geometry_and_sino("curve", (4, 8, 10))
    sino_rc = sino_uv.transpose(1, 2).contiguous()

    # 1. LearnableHilbertWindow + LearnableCF1Derivative through KatNet
    win = LearnableHilbertWindow(n_freq_knots=16, initial_filter_name="shepp-logan")
    cf1 = LearnableCF1Derivative()
    model = KatNet(learnable_hilbert_window=win, cf1_module=cf1)
    vol = model(sino_rc, geom, hu_calibration=False, z_chunk_size=2, stream_filtering=True)
    loss = (vol * vol).sum()
    loss.backward()
    assert win.raw_freq_knots.grad is not None and torch.isfinite(win.raw_freq_knots.grad).all()
    assert float(win.raw_freq_knots.grad.abs().max()) > 0.0
    assert cf1.residual_kernel.grad is not None and torch.isfinite(cf1.residual_kernel.grad).all()
    assert float(cf1.residual_kernel.grad.abs().max()) > 0.0

    # 2. projection_adapter + hilbert_adapter on CF345MergedModule
    proj_scale = nn.Parameter(torch.tensor(1.0))
    hilb_scale = nn.Parameter(torch.tensor(1.0))

    class ScaleAdapter(nn.Module):
        def __init__(self, param):
            super().__init__()
            self.param = param

        def forward(self, *tensors):
            return tensors[-1] * self.param

    cf345 = CF345MergedModule(
        filter_name="shepp-logan",
        projection_adapter=ScaleAdapter(proj_scale),
        hilbert_adapter=ScaleAdapter(hilb_scale),
    )
    vol2 = katsevich_reconstruct_pipeline(
        sino_rc, geom, device="cpu", hu_calibration=False,
        cf1_module=DifferentiableCF1Curve(),
        cf345_module=cf345,
        backprojection_module=KatsevichBackprojectionGPU(),
        z_chunk_size=2,
    )
    (vol2 * vol2).sum().backward()
    assert proj_scale.grad is not None and abs(float(proj_scale.grad)) > 0.0
    assert hilb_scale.grad is not None and abs(float(hilb_scale.grad)) > 0.0


def test_katnet_accepts_tensor_geometry_coords_without_numpy():
    """Regression for CUDA crash: KatNet shell must never call np.asarray on coordinate tensors."""
    geom, _, _, _, sino_uv, _, _, _ = _tiny_geometry_and_sino("curve", (4, 8, 10))
    for attr in (
        "col_coords", "row_coords", "cf1_col_coords", "cf1_row_coords",
        "source_pos", "gantry_movements", "x_coord", "y_coord", "z_coord",
    ):
        setattr(geom, attr, torch.as_tensor(getattr(geom, attr), dtype=torch.float32).requires_grad_(True))

    class SubclassCF345(CF345MergedModule):
        def forward(self, *args, **kwargs):
            return super().forward(*args, **kwargs)

    out = katsevich_reconstruct_pipeline(
        sino_uv.transpose(1, 2).contiguous(),
        geom,
        device="cpu",
        hu_calibration=False,
        cf345_module=SubclassCF345(filter_name="shepp-logan"),
        z_chunk_size=2,
    )
    assert out.shape == (4, 8, 10) and torch.isfinite(out).all()
