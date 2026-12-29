"""Synthetic verification tests for opt-in accelerated analytical reconstruction."""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from KatNet import (
    KatNet,
    cylindrical_surface,
    flat_surface,
    helical_trajectory,
    katsevich,
    katsevich_reconstruct_pipeline,
)
from KatNet.baseline import recon_batch, recon_fdk, recon_kat, recon_wfbp, wfbp_lowmem
from KatNet.core.backprojection import (
    active_z_slice_indices_for_piline,
    backproject_chunk,
    backproject_chunk_accelerated,
    katsevich_backproject,
)
from KatNet.core.pi_line import PiLineIndexTheta, find_lambda_range_by_pi_line
from KatNet.train.learnable_hilbert_window import LearnableHilbertWindow


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(b.ravel()))
    return float(np.linalg.norm((a - b).ravel())) / max(denom, 1e-12)


def _make_synthetic_helical_scan(
    *,
    n_per_turn: int = 48,
    n_turns: int = 4,
    n_rows: int = 12,
    n_cols: int = 32,
    pitch: float = 16.0,
    descending: bool = False,
    lambda_0: float = 0.0,
    detector_mode: str = "curve",
    n_z: int = 6,
    n_xy: int = 12,
    z_span_mm: float = 18.0,
    z_shift_mm: float = 0.0,
    seed: int = 2026,
    source_pos_dtype=np.float32,
) -> tuple[np.ndarray, SimpleNamespace]:
    """Build a nontrivial, asymmetric synthetic helical scan for CPU parity tests."""
    rng = np.random.default_rng(seed)
    n_views = n_per_turn * n_turns
    sod, sdd = 500.0, 900.0
    step_sign = -1.0 if descending else 1.0
    delta_s = step_sign * (2.0 * math.pi / n_per_turn)
    pitch_signed = step_sign * abs(float(pitch))
    steps = np.arange(n_views, dtype=np.float64)
    source_pos_f64 = steps * delta_s
    gantry_mov_f64 = steps * delta_s * (pitch_signed / (2.0 * math.pi))
    gantry_begin_z = float(lambda_0) * (pitch_signed / (2.0 * math.pi))

    if detector_mode == "curve":
        col_coords = np.linspace(-0.22, 0.22, n_cols, dtype=np.float64)
    else:
        col_coords = np.linspace(-180.0, 180.0, n_cols, dtype=np.float64)
    row_coords = np.linspace(-14.0, 14.0, n_rows, dtype=np.float64)
    du = float(col_coords[1] - col_coords[0])
    dw = float(row_coords[1] - row_coords[0])

    if detector_mode == "curve":
        alpha_m = du * n_cols / 2.0
    else:
        alpha_m = math.atan((n_cols * du / 2.0) / sdd)
    m_psi = max(2, int(0.5 * n_rows * (1.0 + (math.pi / 2.0 + alpha_m) * math.tan(alpha_m))))
    psi_sign = 1.0 if pitch_signed >= 0.0 else -1.0
    psi_list = (np.linspace(-math.pi / 2.0 - alpha_m, math.pi / 2.0 + alpha_m, 2 * m_psi + 1) * psi_sign).astype(np.float32)

    z_mid = gantry_begin_z + float(gantry_mov_f64[n_views // 2]) + float(z_shift_mm)
    x_coord = np.linspace(-36.0, 36.0, n_xy, dtype=np.float32)
    y_coord = np.linspace(-32.0, 40.0, n_xy, dtype=np.float32)
    z_coord = np.linspace(z_mid - 0.5 * z_span_mm, z_mid + 0.5 * z_span_mm, n_z, dtype=np.float32)

    # Nontrivial asymmetric projection signal (smooth lobes + structured random ripple).
    ang_mod = np.sin(1.7 * (lambda_0 + source_pos_f64)) + 0.45 * np.cos(3.1 * (lambda_0 + source_pos_f64))
    u_prof = np.exp(-((np.linspace(-1.0, 1.0, n_cols) - 0.15) / 0.45) ** 2)
    v_prof = 1.0 + 0.25 * np.linspace(-1.0, 1.0, n_rows)
    sino = (
        0.5 * (1.0 + 0.35 * ang_mod[:, None, None]) * v_prof[None, :, None] * u_prof[None, None, :]
        + 0.15 * rng.standard_normal((n_views, n_rows, n_cols))
    ).astype(np.float32)

    geom = SimpleNamespace(
        detector_mode=detector_mode,
        detector_cols=n_cols,
        detector_rows=n_rows,
        detector_rows_center=n_rows / 2.0,
        detector_psize_u=np.float32(du),
        detector_psize_w=np.float32(dw),
        col_coords=col_coords.astype(np.float32),
        row_coords=row_coords.astype(np.float32),
        cf1_col_coords=(col_coords + 0.5 * du).astype(np.float32),
        cf1_row_coords=row_coords.astype(np.float32),
        psi_list=psi_list,
        sod=np.float32(sod),
        sdd=np.float32(sdd),
        pitch_per_turn_orig=np.float32(pitch_signed),
        projections_per_2pi=n_per_turn,
        total_projs=n_views,
        delta_s=np.float32(delta_s),
        lambda_0=np.float32(lambda_0),
        source_pos=source_pos_f64.astype(source_pos_dtype),
        gantry_begin_z=np.float32(gantry_begin_z),
        gantry_movements=gantry_mov_f64.astype(source_pos_dtype),
        x_coord=x_coord,
        y_coord=y_coord,
        z_coord=z_coord,
        hu_factor=np.float32(0.02),
        td_smoothing=np.float32(0.6),
        flip_x_direction=False,
    )
    return sino, geom


def _bp_common_kwargs(geom: SimpleNamespace, z_chunk: torch.Tensor):
    x = torch.as_tensor(geom.x_coord, dtype=torch.float32)
    y = torch.as_tensor(geom.y_coord, dtype=torch.float32)
    x_grid, y_grid = torch.meshgrid(x, y, indexing="xy")
    x_vox = x_grid.view(1, 1, y.numel(), x.numel())
    y_vox = y_grid.view(1, 1, y.numel(), x.numel())
    src_angles = float(geom.lambda_0) + torch.as_tensor(
        np.asarray(geom.source_pos, dtype=np.float64), dtype=torch.float64
    )
    src_z = float(geom.gantry_begin_z) + torch.as_tensor(
        np.asarray(geom.gantry_movements, dtype=np.float64), dtype=torch.float64
    )
    return dict(
        view_angles=src_angles,
        source_z=src_z,
        z_offset=0.0,
        delta_s=float(geom.delta_s),
        lambda_0=float(geom.lambda_0),
        pitch_per_turn_orig=float(geom.pitch_per_turn_orig),
        sod=float(geom.sod),
        sdd=float(geom.sdd),
        detector_mode=str(geom.detector_mode),
        detector_psize_u=float(geom.detector_psize_u),
        detector_psize_w=float(geom.detector_psize_w),
        detector_cols=int(geom.detector_cols),
        detector_rows=int(geom.detector_rows),
        col_coords=geom.col_coords,
        row_coords=geom.row_coords,
        x=x,
        y=y,
        z_chunk=z_chunk,
        x_vox=x_vox,
        y_vox=y_vox,
        dx=float(x[1] - x[0]),
        dy=float(y[1] - y[0]),
        device=torch.device("cpu"),
        dtype=torch.float32,
        lambda_range_method="pi_line",
    )


def test_exact_pi_step_isolates_float32_block_origin_quantization():
    """Controlled synthetic block-origin test sensitive to float32 subtraction."""
    n_per_turn = 2304
    delta_s = 2.0 * math.pi / n_per_turn
    # Float32 view angles near ~47-50 rad where theta[i+1] - theta[i] quantizes by +/-1 ULP.
    n_views = 18500
    view_angles64 = torch.arange(n_views, dtype=torch.float64) * delta_s
    # Match katsevich_backproject's phi_all = lambda_0 + lambdas_t + 0.5 * delta_s in float32.
    theta_all = view_angles64.to(torch.float32) + 0.5 * float(delta_s)
    sod = 595.0
    pitch = 38.4
    h = pitch / (2.0 * math.pi * sod)
    x = torch.linspace(-80.0, 80.0, 8, dtype=torch.float32)
    y = torch.linspace(-80.0, 80.0, 8, dtype=torch.float32)

    # Probe z coordinates corresponding to views around ~17200 (~47 rad).
    z_base = float(theta_all[17200].item()) * (pitch / (2.0 * math.pi))
    z_slab = torch.linspace(z_base - 6.0, z_base + 6.0, 8, dtype=torch.float32)

    raw_steps = []
    exact_steps = []
    for start_off in range(0, 6):
        z_sub = z_slab[start_off : start_off + 3]
        _, _, it_raw = find_lambda_range_by_pi_line(
            x=x, y=y, z=z_sub, h=h, R=sod, delta_s=delta_s, lambda_0=0.0,
            theta_all=theta_all, total_projs=n_views, exact_step=False,
        )
        _, _, it_exact = find_lambda_range_by_pi_line(
            x=x, y=y, z=z_sub, h=h, R=sod, delta_s=delta_s, lambda_0=0.0,
            theta_all=theta_all, total_projs=n_views, exact_step=True,
        )
        raw_steps.append(float(it_raw.step.item()))
        exact_steps.append(float(it_exact.step.item()))

    # Baseline float32 subtraction drifts across block origins; exact_step is invariant.
    assert max(raw_steps) - min(raw_steps) > 1e-6
    assert len(set(exact_steps)) == 1
    assert math.isclose(exact_steps[0], delta_s, rel_tol=1e-6)

    # Verify reconstruction origin sensitivity directly with CF1-scale (O(1/delta_s)) filtered data.
    # Choose two z-chunk origins whose starting views have distinct float32 step ULP values.
    origin_pairs = [offset for offset in range(1, 5) if raw_steps[offset] != raw_steps[0]]
    assert origin_pairs, "Expected at least two z-chunk origins with different float32 step quantization"
    off = origin_pairs[0]
    target_z = z_slab[off : off + 1]
    z_block_a = z_slab[: off + 2]
    z_block_b = z_slab[off : off + 2]

    # Build synthetic filtered data with O(1/delta_s) magnitude (typical of CF1 angular derivatives).
    torch.manual_seed(11)
    n_rows, n_cols = 8, 16
    cf1_scale = float(sod / delta_s)
    g_filt = (torch.ones((n_views, n_rows, n_cols), dtype=torch.float32) + 0.5 * torch.randn((n_views, n_rows, n_cols), dtype=torch.float32)) * cf1_scale
    col_coords = np.linspace(-0.25, 0.25, n_cols, dtype=np.float32)
    row_coords = np.linspace(-18.0, 18.0, n_rows, dtype=np.float32)
    x_grid, y_grid = torch.meshgrid(x, y, indexing="xy")
    x_vox = x_grid.view(1, 1, y.numel(), x.numel())
    y_vox = y_grid.view(1, 1, y.numel(), x.numel())
    source_z64 = view_angles64 * (pitch / (2.0 * math.pi))

    common = dict(
        g_filtered=g_filt,
        view_angles=view_angles64,
        source_z=source_z64,
        delta_s=delta_s,
        lambda_0=0.0,
        pitch_per_turn_orig=pitch,
        sod=sod,
        sdd=1085.6,
        detector_mode="curve",
        detector_psize_u=float(col_coords[1] - col_coords[0]),
        detector_psize_w=float(row_coords[1] - row_coords[0]),
        detector_cols=n_cols,
        detector_rows=n_rows,
        col_coords=col_coords,
        row_coords=row_coords,
        x=x,
        y=y,
        x_vox=x_vox,
        y_vox=y_vox,
        dx=float(x[1] - x[0]),
        dy=float(y[1] - y[0]),
        device=torch.device("cpu"),
        dtype=torch.float32,
        backproject_lambda_chunk_size=32,
    )

    # Default (quantized step): block origin A vs B disagrees on the shared slice target_z.
    a_def = katsevich_backproject(z_chunk=z_block_a, accelerated=False, exact_pi_step=False, **common)[off]
    b_def = katsevich_backproject(z_chunk=z_block_b, accelerated=False, exact_pi_step=False, **common)[0]
    diff_def = float((a_def - b_def).abs().max().item())
    assert diff_def > 1e-4, f"Expected measurable block-origin discrepancy, got {diff_def}"

    # Step fix alone (unpruned): eliminates block-origin discrepancy by orders of magnitude.
    a_step = katsevich_backproject(z_chunk=z_block_a, accelerated=False, exact_pi_step=True, **common)[off]
    b_step = katsevich_backproject(z_chunk=z_block_b, accelerated=False, exact_pi_step=True, **common)[0]
    diff_step = float((a_step - b_step).abs().max().item())
    scale_step = float(a_step.abs().max().item())
    assert diff_step <= 1e-5 * scale_step + 1e-6
    assert diff_step < diff_def * 0.05

    # Full accelerated path (step fix + pruning + hoisting) matches unpruned exact_step reference.
    a_acc = katsevich_backproject(z_chunk=z_block_a, accelerated=True, **common)[off]
    b_acc = katsevich_backproject(z_chunk=z_block_b, accelerated=True, **common)[0]
    assert float((a_acc - a_step).abs().max().item()) <= 1e-6 * scale_step + 1e-7
    assert float((b_acc - b_step).abs().max().item()) <= 1e-6 * float(b_step.abs().max().item()) + 1e-7
    assert float((a_acc - b_acc).abs().max().item()) <= 1e-5 * scale_step + 1e-6
    assert target_z.numel() == 1


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("detector_mode", ["curve", "flat"])
@pytest.mark.parametrize("interp_mode", ["bilinear", "bicubic"])
@pytest.mark.parametrize("lambda_0", [0.0, 75.0])
def test_katsevich_backproject_accelerated_matches_unpruned_exact_step(
    descending: bool, detector_mode: str, interp_mode: str, lambda_0: float
):
    """Accelerated PI-line backprojection matches unpruned exact-step across directions, offsets, detectors."""
    sino, geom = _make_synthetic_helical_scan(
        descending=descending,
        detector_mode=detector_mode,
        lambda_0=lambda_0,
        n_z=7,
        z_span_mm=26.0,
    )
    g_filt = torch.from_numpy(sino)
    # Non-monotonic z order exercises non-contiguous active slice selection too.
    z_order = torch.as_tensor(geom.z_coord[[0, 5, 2, 6, 1, 4, 3]], dtype=torch.float32)
    kwargs = _bp_common_kwargs(geom, z_order)
    kwargs["interp_mode"] = interp_mode

    for lam_chunk in (5, 19):
        ref = katsevich_backproject(
            g_filt,
            backproject_lambda_chunk_size=lam_chunk,
            accelerated=False,
            exact_pi_step=True,
            **kwargs,
        )
        acc = katsevich_backproject(
            g_filt,
            backproject_lambda_chunk_size=lam_chunk,
            accelerated=True,
            **kwargs,
        )
        assert torch.isfinite(acc).all()
        max_abs = float((acc - ref).abs().max().item())
        scale = float(ref.abs().max().item())
        assert max_abs <= 1e-6 * scale + 1e-7
        assert _rel_l2(acc.numpy(), ref.numpy()) <= 1e-6


def test_katsevich_boundary_and_empty_coverage_and_chunking():
    """Partial boundary support and empty slice coverage match unpruned exact-step reference."""
    sino, geom = _make_synthetic_helical_scan(n_turns=3, n_per_turn=48, n_z=6, z_span_mm=10.0)
    g_filt = torch.from_numpy(sino)
    z_min_src = float(geom.gantry_begin_z + np.min(geom.gantry_movements))
    z_max_src = float(geom.gantry_begin_z + np.max(geom.gantry_movements))
    # Mix interior slices, boundary slices (partial PI support), and slices outside the scan.
    z_mixed = torch.tensor(
        [
            z_min_src - 20.0,
            z_min_src + 1.0,
            0.5 * (z_min_src + z_max_src),
            z_max_src - 1.0,
            z_max_src + 20.0,
        ],
        dtype=torch.float32,
    )
    kwargs = _bp_common_kwargs(geom, z_mixed)
    ref = katsevich_backproject(
        g_filt, backproject_lambda_chunk_size=11, accelerated=False, exact_pi_step=True, **kwargs
    )
    acc = katsevich_backproject(
        g_filt, backproject_lambda_chunk_size=11, accelerated=True, **kwargs
    )
    assert torch.all(acc[0] == 0.0)
    assert torch.all(acc[-1] == 0.0)
    scale = float(ref.abs().max().item())
    assert float((acc - ref).abs().max().item()) <= 1e-6 * scale + 1e-7

    # Also test chunking invariance across z_chunk_size in KatNet pipeline.
    vol_z1 = katsevich_reconstruct_pipeline(
        g_filt, geom, device="cpu", hu_calibration=False, z_chunk_size=1,
        backproject_lambda_chunk_size=12, accelerated=True,
    )
    vol_z3 = katsevich_reconstruct_pipeline(
        g_filt, geom, device="cpu", hu_calibration=False, z_chunk_size=3,
        backproject_lambda_chunk_size=12, accelerated=True,
    )
    assert float((vol_z1 - vol_z3).abs().max().item()) <= 1e-6 * float(vol_z1.abs().max().item()) + 1e-7


def test_katnet_window_and_projection_gradients_and_katsevich_z_offset_grad():
    """Preserve exact forward and backward gradients through KatNet window, projections, and z_offset."""
    sino_np, geom = _make_synthetic_helical_scan(
        n_turns=3, n_per_turn=48, n_rows=10, n_cols=24, n_z=5, n_xy=10, z_span_mm=14.0,
    )
    # 1. KatNet learnable Hilbert window + projection sinogram gradients vs unpruned exact-step reference.
    from KatNet.layers.backprojection import KatsevichBackprojectionGPU

    class _ExactStepUnprunedBP(KatsevichBackprojectionGPU):
        """Unpruned reference backprojection using exact_pi_step=True (no active-slice pruning)."""

        def forward(
            self,
            g_filtered,
            gantry_begin_z,
            gantry_movements,
            total_projs,
            source_pos,
            lambda_0,
            delta_s,
            pitch_per_turn_orig,
            sod,
            sdd,
            detector_mode,
            detector_psize_u,
            detector_psize_w,
            detector_cols,
            detector_rows,
            col_coords,
            row_coords,
            x,
            y,
            z_chunk,
            x_vox,
            y_vox,
            Nx,
            Ny,
            dx,
            dy,
            td_mask=None,
            device=None,
            g_filtered_provider=None,
        ):
            del total_projs, Nx, Ny
            dev = torch.device(device) if device is not None else x_vox.device
            dtype = x_vox.dtype if x_vox.dtype in (torch.float32, torch.float64) else torch.float32
            src_angles = float(lambda_0) + torch.as_tensor(np.asarray(source_pos, dtype=np.float64), device=dev, dtype=torch.float64)
            src_z = float(gantry_begin_z) + torch.as_tensor(np.asarray(gantry_movements, dtype=np.float64), device=dev, dtype=torch.float64)
            return katsevich_backproject(
                g_filtered=g_filtered,
                view_angles=src_angles,
                source_z=src_z,
                z_offset=0.0,
                delta_s=float(delta_s),
                lambda_0=float(lambda_0),
                pitch_per_turn_orig=float(pitch_per_turn_orig),
                sod=float(sod),
                sdd=float(sdd),
                detector_mode=detector_mode,
                detector_psize_u=float(detector_psize_u),
                detector_psize_w=float(detector_psize_w),
                detector_cols=int(detector_cols),
                detector_rows=int(detector_rows),
                col_coords=col_coords,
                row_coords=row_coords,
                x=x,
                y=y,
                z_chunk=z_chunk,
                x_vox=x_vox,
                y_vox=y_vox,
                dx=float(dx),
                dy=float(dy),
                td_mask=td_mask,
                device=dev,
                dtype=dtype,
                lambda_range_method=self.lambda_range_method,
                backproject_lambda_chunk_size=self.backproject_lambda_chunk_size,
                g_filtered_provider=g_filtered_provider,
                interp_mode=self.interp_mode,
                accelerated=False,
                exact_pi_step=True,
            )

    def _run_katnet(accelerated: bool, *, use_exact_unpruned: bool = False):
        win = LearnableHilbertWindow(n_freq_knots=8, max_gain_change=0.35, initial_filter_name="shepp-logan")
        with torch.no_grad():
            win.raw_freq_knots.copy_(torch.linspace(-0.2, 0.3, 8))
        sino_t = torch.tensor(sino_np, dtype=torch.float32, requires_grad=True)
        model = KatNet(
            filter_name="shepp-logan",
            backproject_lambda_chunk_size=10,
            learnable_hilbert_window=win,
            accelerated=accelerated,
        )
        if use_exact_unpruned:
            model.backprojection = _ExactStepUnprunedBP(backproject_lambda_chunk_size=10)
        out = model(
            sino_t, geom, device="cpu", hu_calibration=False,
            z_chunk_size=3, stream_filtering=True,
        )
        loss = (out * torch.linspace(0.5, 1.5, out.numel()).reshape_as(out)).sum()
        g_sino, g_win = torch.autograd.grad(loss, (sino_t, win.raw_freq_knots))
        return out.detach(), g_sino.detach(), g_win.detach()

    out_ref, g_sino_ref, g_win_ref = _run_katnet(False, use_exact_unpruned=True)
    out_acc, g_sino_acc, g_win_acc = _run_katnet(True)
    assert torch.isfinite(out_acc).all()
    assert torch.isfinite(g_sino_acc).all() and float(g_sino_acc.abs().max()) > 0.0
    assert torch.isfinite(g_win_acc).all() and float(g_win_acc.abs().max()) > 0.0
    scale_out = float(out_ref.abs().max().item())
    assert float((out_acc - out_ref).abs().max().item()) <= 1e-6 * scale_out + 1e-7
    torch.testing.assert_close(g_sino_acc, g_sino_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(g_win_acc, g_win_ref, rtol=1e-5, atol=1e-6)

    # Override forward(accelerated=False) on an accelerated KatNet instance.
    model_acc = KatNet(filter_name="shepp-logan", backproject_lambda_chunk_size=10, accelerated=True)
    with torch.no_grad():
        sino_t = torch.from_numpy(sino_np)
        out_override = model_acc(
            sino_t, geom, device="cpu", hu_calibration=False,
            z_chunk_size=3, stream_filtering=True, accelerated=False,
        )
        out_base = KatNet(filter_name="shepp-logan", backproject_lambda_chunk_size=10, accelerated=False)(
            sino_t, geom, device="cpu", hu_calibration=False,
            z_chunk_size=3, stream_filtering=True,
        )
    assert float((out_override - out_base).abs().max().item()) == 0.0

    # Custom KatsevichBackprojectionGPU subclass must NOT be replaced when toggling accelerated.
    class _ZeroBackprojSubclass(KatsevichBackprojectionGPU):
        def forward(self, *args, **kwargs):
            z_chunk = kwargs["z_chunk"]
            x_vox = kwargs["x_vox"]
            return torch.zeros((int(z_chunk.numel()), int(x_vox.shape[2]), int(x_vox.shape[3])), dtype=x_vox.dtype)

    model_custom = KatNet(filter_name="shepp-logan", backproject_lambda_chunk_size=10, accelerated=False)
    model_custom.backprojection = _ZeroBackprojSubclass(backproject_lambda_chunk_size=10)
    with torch.no_grad():
        out_custom = model_custom(
            torch.from_numpy(sino_np), geom, device="cpu", hu_calibration=False,
            z_chunk_size=3, stream_filtering=True, accelerated=True,
        )
    assert float(out_custom.abs().max().item()) == 0.0

    # Legacy pickled/deserialized KatNet and KatsevichBackprojectionGPU lacking `accelerated` attribute.
    legacy_model = KatNet(filter_name="shepp-logan", backproject_lambda_chunk_size=10)
    delattr(legacy_model, "accelerated")
    delattr(legacy_model.backprojection, "accelerated")
    with torch.no_grad():
        out_legacy = legacy_model(
            torch.from_numpy(sino_np), geom, device="cpu", hu_calibration=False,
            z_chunk_size=3, stream_filtering=True,
        )
    assert float((out_legacy - out_base).abs().max().item()) == 0.0

    # 2. Trajectory functional katsevich() gradient w.r.t. sinogram and differentiable delta_z in float64.
    n_views = geom.total_projs
    angles64 = np.arange(n_views, dtype=np.float64) * float(geom.delta_s)
    z64 = angles64 * (float(geom.pitch_per_turn_orig) / (2.0 * math.pi))
    z_center = float(np.mean(z64))
    sino_uv_base = torch.from_numpy(sino_np).transpose(1, 2).contiguous().to(torch.float64)

    def _run_func(accelerated: bool):
        sino_uv = sino_uv_base.clone().requires_grad_(True)
        delta_z = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        src, det, du_v, dv_v = helical_trajectory(
            angles64, z64, sod=float(geom.sod), sdd=float(geom.sdd), dtype=torch.float64
        )
        ez = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
        traj = (src + delta_z * ez, det + delta_z * ez, du_v, dv_v)
        vol = katsevich(
            sino_uv,
            traj,
            (5, 8, 8),
            angles=angles64,
            detector_spacing=(float(geom.detector_psize_u) * float(geom.sdd), float(geom.detector_psize_w)),
            voxel_spacing=(3.0, 6.0, 6.0),
            isocenter=(0.0, 0.0, z_center),
            detector_surface=cylindrical_surface(float(geom.sdd)),
            pitch=float(geom.pitch_per_turn_orig),
            window="shepp-logan",
            z_chunk_size=5,
            backproject_chunk_size=12,
            accelerated=accelerated,
            dtype=torch.float64,
        )
        loss = (vol * torch.linspace(-1.0, 1.0, vol.numel(), dtype=torch.float64).reshape_as(vol)).sum()
        g_sino, g_dz = torch.autograd.grad(loss, (sino_uv, delta_z))
        return vol.detach(), g_sino.detach(), g_dz.detach()

    vol_f_ref, gs_f_ref, gdz_f_ref = _run_func(False)
    vol_f_acc, gs_f_acc, gdz_f_acc = _run_func(True)
    torch.testing.assert_close(vol_f_acc, vol_f_ref, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(gs_f_acc, gs_f_ref, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(gdz_f_acc, gdz_f_ref, rtol=1e-10, atol=1e-11)

    # 3. Partial AND all-empty-chunk coverage with requires_grad=True preserve finite zero gradients.
    sino_empty = torch.tensor(sino_np, dtype=torch.float32, requires_grad=True)
    z_partial = torch.tensor([z_center, z_center + 80.0], dtype=torch.float32)
    out_partial = katsevich_backproject(
        sino_empty,
        backproject_lambda_chunk_size=12,
        accelerated=True,
        **_bp_common_kwargs(geom, z_partial),
    )
    assert torch.all(out_partial[1] == 0.0)
    g_empty = torch.autograd.grad(out_partial[1].sum(), sino_empty)[0]
    assert torch.isfinite(g_empty).all()
    assert float(g_empty.abs().max().item()) == 0.0

    # All-empty z-chunk where every slice lies strictly outside the scan's view support
    # while margin=1 still retains >= 2 boundary views: every subchunk skips all slices.
    from KatNet.core.backprojection import _katsevich_backproject_pi_line_accelerated
    sino_all_empty = torch.tensor(sino_np, dtype=torch.float32, requires_grad=True)
    kw_ae = _bp_common_kwargs(geom, torch.tensor([z_center, z_center + 1.0], dtype=torch.float32))
    theta_sub = torch.as_tensor(angles64[:4], dtype=torch.float32)
    # Place PI intervals strictly above theta_sub + 0.5*step so active_js == [] for every subchunk.
    far_s_b = torch.full((kw_ae["x_vox"].shape[2], kw_ae["x_vox"].shape[3], 2), float(theta_sub[-1].item()) + 10.0, dtype=torch.float32)
    far_s_t = far_s_b + 3.0
    idx_empty = PiLineIndexTheta(theta_sub, far_s_b, far_s_t, step=abs(float(geom.delta_s)))
    z_ae_t = torch.tensor([z_center, z_center + 1.0], dtype=torch.float32, requires_grad=True)
    out_ae = _katsevich_backproject_pi_line_accelerated(
        g_filtered_range=sino_all_empty[:4],
        index_theta=idx_empty,
        lam_start=0,
        cos_all=torch.cos(theta_sub),
        sin_all=torch.sin(theta_sub),
        z_pos_filtered=torch.as_tensor(z64[:4], dtype=torch.float32),
        z_chunk_t=z_ae_t,
        x_vox=kw_ae["x_vox"],
        y_vox=kw_ae["y_vox"],
        delta_s=float(geom.delta_s),
        detector_mode=str(geom.detector_mode),
        detector_psize_u=float(geom.detector_psize_u),
        detector_psize_w=float(geom.detector_psize_w),
        detector_cols=int(geom.detector_cols),
        detector_rows=int(geom.detector_rows),
        sod=float(geom.sod),
        sdd=float(geom.sdd),
        col_coords=geom.col_coords,
        row_coords=geom.row_coords,
        device=torch.device("cpu"),
        dtype=torch.float32,
        step_chunk=2,
        interp_mode="bilinear",
    )
    assert torch.all(out_ae == 0.0)
    g_ae_sino, g_ae_z = torch.autograd.grad(out_ae.sum(), (sino_all_empty, z_ae_t))
    assert torch.isfinite(g_ae_sino).all() and float(g_ae_sino.abs().max().item()) == 0.0
    assert torch.isfinite(g_ae_z).all() and float(g_ae_z.abs().max().item()) == 0.0

    # Also verify all-empty autograd connectivity when ONLY source_z or ONLY view_angles requires grad.
    for grad_target in ("source_z", "view_angles"):
        sz_t = torch.tensor(z64[:4], dtype=torch.float32, requires_grad=(grad_target == "source_z"))
        va_t = torch.tensor(angles64[:4], dtype=torch.float32, requires_grad=(grad_target == "view_angles"))
        out_only = _katsevich_backproject_pi_line_accelerated(
            g_filtered_range=torch.from_numpy(sino_np[:4]),
            index_theta=idx_empty,
            lam_start=0,
            cos_all=torch.cos(va_t),
            sin_all=torch.sin(va_t),
            z_pos_filtered=sz_t,
            z_chunk_t=torch.tensor([z_center, z_center + 1.0], dtype=torch.float32),
            x_vox=kw_ae["x_vox"],
            y_vox=kw_ae["y_vox"],
            delta_s=float(geom.delta_s),
            detector_mode=str(geom.detector_mode),
            detector_psize_u=float(geom.detector_psize_u),
            detector_psize_w=float(geom.detector_psize_w),
            detector_cols=int(geom.detector_cols),
            detector_rows=int(geom.detector_rows),
            sod=float(geom.sod),
            sdd=float(geom.sdd),
            col_coords=geom.col_coords,
            row_coords=geom.row_coords,
            device=torch.device("cpu"),
            dtype=torch.float32,
            step_chunk=2,
            interp_mode="bilinear",
        )
        target_tensor = sz_t if grad_target == "source_z" else va_t
        g_only = torch.autograd.grad(out_only.sum(), target_tensor)[0]
        assert torch.isfinite(g_only).all() and float(g_only.abs().max().item()) == 0.0

    # Also verify all-empty autograd connectivity when ONLY PI-line x or y requires grad (with detached x_vox/y_vox).
    # Place z so s_t_max == phi_all[0] - 0.75 * delta_s: margin=1 retains views [0, 2) with strictly zero overlap.
    phi0 = float(angles64[0]) + 0.5 * float(geom.delta_s)
    z_probe = torch.tensor([float(z64[0])], dtype=torch.float32)
    _, _, probe_idx = find_lambda_range_by_pi_line(
        x=torch.as_tensor(geom.x_coord, dtype=torch.float32),
        y=torch.as_tensor(geom.y_coord, dtype=torch.float32),
        z=z_probe,
        h=float(geom.pitch_per_turn_orig) / (2.0 * math.pi * float(geom.sod)),
        R=float(geom.sod),
        delta_s=float(geom.delta_s),
        lambda_0=float(geom.lambda_0),
        theta_all=torch.as_tensor(angles64 + 0.5 * float(geom.delta_s), dtype=torch.float32),
        total_projs=int(geom.total_projs),
        exact_step=True,
    )
    target_s_t_max = phi0 - 0.75 * abs(float(geom.delta_s))
    dz_shift = (target_s_t_max - float(probe_idx.s_t_p.max().item())) * (float(geom.pitch_per_turn_orig) / (2.0 * math.pi))
    z_empty_exact = float(z_probe[0].item()) + dz_shift
    for axis in ("x", "y"):
        kw_xy = _bp_common_kwargs(geom, torch.tensor([z_empty_exact], dtype=torch.float32))
        kw_xy["x"] = kw_xy["x"].detach().clone().requires_grad_(axis == "x")
        kw_xy["y"] = kw_xy["y"].detach().clone().requires_grad_(axis == "y")
        kw_xy["x_vox"] = kw_xy["x_vox"].detach()
        kw_xy["y_vox"] = kw_xy["y_vox"].detach()
        out_xy = katsevich_backproject(
            torch.from_numpy(sino_np),
            backproject_lambda_chunk_size=4,
            accelerated=True,
            **kw_xy,
        )
        assert torch.all(out_xy == 0.0)
        grad_xy = torch.autograd.grad(out_xy.sum(), kw_xy[axis])[0]
        assert torch.isfinite(grad_xy).all() and float(grad_xy.abs().max().item()) == 0.0


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("lambda_0", [0.0, 90.0])
def test_helical_fdk_accelerated_parity(descending: bool, lambda_0: float):
    """Helical FDK accelerated backprojection matches unpruned baseline across directions, offsets, chunking."""
    sino, geom = _make_synthetic_helical_scan(
        n_turns=4, n_per_turn=48, descending=descending, lambda_0=lambda_0,
        n_z=7, z_span_mm=28.0,
    )
    # Non-monotonic z order + boundary slices.
    geom.z_coord = geom.z_coord[[0, 6, 2, 5, 1, 4, 3]].copy()
    filt_cpu, u_flat, v_flat = recon_fdk.filter_all_projections(
        sino, geom, device=torch.device("cpu"), dtype=torch.float32,
        filter_name="ram-lak", view_chunk_size=32,
    )
    for z_chunk, v_chunk in [(3, 11), (7, 16)]:
        ref = recon_fdk.backproject_helical_fdk(
            filt_cpu, u_flat, v_flat, geom,
            device=torch.device("cpu"), dtype=torch.float32,
            z_chunk_size=z_chunk, view_chunk_size=v_chunk,
            accelerated=False,
        ).numpy()
        acc = recon_fdk.backproject_helical_fdk(
            filt_cpu, u_flat, v_flat, geom,
            device=torch.device("cpu"), dtype=torch.float32,
            z_chunk_size=z_chunk, view_chunk_size=v_chunk,
            accelerated=True,
        ).numpy()
        assert np.isfinite(acc).all()
        scale = float(np.max(np.abs(ref)))
        assert float(np.max(np.abs(acc - ref))) <= 1e-6 * scale + 1e-7
        assert _rel_l2(acc, ref) <= 1e-6


@pytest.mark.parametrize("window", ["none", "ram-lak", "hann"])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("lambda_0", [0.0, 120.0])
def test_wfbp_and_wfbp_lowmem_accelerated_parity_and_denominators(
    window: str, descending: bool, lambda_0: float
):
    """WFBP and low-memory WFBP match unpruned baseline for Ram-Lak and Hann, preserving denominators & missing_frac."""
    sino, geom = _make_synthetic_helical_scan(
        n_turns=5, n_per_turn=48, descending=descending, lambda_0=lambda_0,
        n_z=6, z_span_mm=24.0,
    )
    sino_ord, geom_ord = recon_wfbp.ascending_view_order(sino, geom)

    ref, mf_ref = recon_wfbp.reconstruct_stierstorfer_wfbp(
        sino_ord, geom_ord, device="cpu", q_param=0.6, window=window,
        z_chunk_size=3, theta_chunk_size=10, accelerated=False,
    )
    acc, mf_acc = recon_wfbp.reconstruct_stierstorfer_wfbp(
        sino_ord, geom_ord, device="cpu", q_param=0.6, window=window,
        z_chunk_size=3, theta_chunk_size=10, accelerated=True,
    )
    assert np.isfinite(acc).all()
    assert mf_acc == mf_ref
    scale = float(np.max(np.abs(ref)))
    assert scale > 0.0
    assert float(np.max(np.abs(acc - ref))) <= 1e-6 * scale + 1e-7
    assert _rel_l2(acc, ref) <= 1e-6

    low_ref, mf_low_ref = wfbp_lowmem.wfbp_reconstruct_lowmem(
        sino, geom, device="cpu", q_param=0.6, window=window,
        row_chunk_size=6, z_chunk_size=3, theta_chunk_size=10, accelerated=False,
    )
    low_acc, mf_low_acc = wfbp_lowmem.wfbp_reconstruct_lowmem(
        sino, geom, device="cpu", q_param=0.6, window=window,
        row_chunk_size=6, z_chunk_size=3, theta_chunk_size=10, accelerated=True,
    )
    assert mf_low_acc == mf_low_ref == mf_ref
    low_scale = float(np.max(np.abs(low_ref)))
    assert float(np.max(np.abs(low_acc - low_ref))) <= 1e-6 * low_scale + 1e-7
    assert _rel_l2(low_acc, low_ref) <= 1e-6

    # Also test partial AND all-empty axial coverage so denominator den == 0 accounting matches exactly.
    geom_partial = SimpleNamespace(**vars(geom_ord))
    z_max_src = float(geom_ord.gantry_begin_z + np.max(geom_ord.gantry_movements))
    z_min_src = float(geom_ord.gantry_begin_z + np.min(geom_ord.gantry_movements))
    geom_partial.z_coord = np.array(
        [z_min_src - 60.0, 0.5 * (z_min_src + z_max_src), z_max_src + 60.0], dtype=np.float32
    )
    ref_p, mf_ref_p = recon_wfbp.reconstruct_stierstorfer_wfbp(
        sino_ord, geom_partial, device="cpu", q_param=0.6, window=window,
        z_chunk_size=2, theta_chunk_size=12, fov_check_z_half_mm=500.0, accelerated=False,
    )
    acc_p, mf_acc_p = recon_wfbp.reconstruct_stierstorfer_wfbp(
        sino_ord, geom_partial, device="cpu", q_param=0.6, window=window,
        z_chunk_size=2, theta_chunk_size=12, fov_check_z_half_mm=500.0, accelerated=True,
    )
    assert mf_acc_p == mf_ref_p and mf_acc_p > 0.0
    assert np.all(acc_p[0] == 0.0) and np.all(acc_p[2] == 0.0)
    assert float(np.max(np.abs(acc_p - ref_p))) <= 1e-6 * float(np.max(np.abs(ref_p))) + 1e-7

    geom_all_empty = SimpleNamespace(**vars(geom_ord))
    geom_all_empty.z_coord = np.array([z_max_src + 80.0, z_max_src + 90.0], dtype=np.float32)
    ref_e, mf_ref_e = recon_wfbp.reconstruct_stierstorfer_wfbp(
        sino_ord, geom_all_empty, device="cpu", q_param=0.6, window=window,
        z_chunk_size=2, theta_chunk_size=12, fov_check_z_half_mm=500.0, accelerated=False,
    )
    acc_e, mf_acc_e = recon_wfbp.reconstruct_stierstorfer_wfbp(
        sino_ord, geom_all_empty, device="cpu", q_param=0.6, window=window,
        z_chunk_size=2, theta_chunk_size=12, fov_check_z_half_mm=500.0, accelerated=True,
    )
    assert mf_acc_e == mf_ref_e == 1.0
    assert np.all(acc_e == 0.0) and np.all(ref_e == 0.0)

    # Directly verify Stierstorfer redundancy denominator `den` is identical between
    # all half-turns and pruned half-turns (for every voxel and base azimuth).
    phi_src = np.asarray(geom_ord.source_pos, dtype=np.float64) + float(geom_ord.lambda_0)
    zs_src = np.asarray(geom_ord.gantry_movements, dtype=np.float64) + float(geom_ord.gantry_begin_z)
    n_theta = int(phi_src.size)
    n_half = int(geom_ord.projections_per_2pi) // 2
    n_k_max = (n_theta + n_half - 1) // n_half
    sod, sdd = float(geom_ord.sod), float(geom_ord.sdd)
    turn_z = float(geom_ord.pitch_per_turn_orig) / (2.0 * math.pi)
    z_intercept = float(zs_src[0] - turn_z * phi_src[0])
    row_mm = np.asarray(geom_ord.row_coords, dtype=np.float64)
    dw_mm = float(geom_ord.detector_psize_w)
    half_det_w = 0.5 * (int(geom_ord.detector_rows) - 1) * dw_mm
    w_min, w_max = float(row_mm[0]), float(row_mm[-1])
    x_np = np.asarray(geom_ord.x_coord, dtype=np.float64)
    y_np = np.asarray(geom_ord.y_coord, dtype=np.float64)
    z_np = np.asarray(geom_ord.z_coord, dtype=np.float64)
    params = recon_wfbp._wfbp_pruning_parameters(
        x_np, y_np, z_np, phi_src,
        sod=sod, sdd=sdd, turn_z=turn_z, z_intercept=z_intercept,
        half_det_w=half_det_w, w_min=w_min, w_max=w_max,
    )
    assert params is not None
    alpha_max, z_cone_margin = params
    active_ks = recon_wfbp.wfbp_active_half_turn_indices(
        z_sub_min=float(np.min(z_np)), z_sub_max=float(np.max(z_np)),
        theta_grid_np=phi_src, n_half=n_half, n_k_max=n_k_max,
        b0=0, b1=min(10, n_half), z_intercept=z_intercept, turn_z=turn_z,
        alpha_max=alpha_max, z_cone_margin=z_cone_margin,
    )
    assert len(active_ks) < n_k_max

    def _compute_den(ks):
        col_rad = np.asarray(geom_ord.col_coords, dtype=np.float64)
        t_max = sod * math.sin(float(np.max(np.abs(col_rad))))
        n_t = int(geom_ord.detector_cols)
        dt_mm = float(2.0 * t_max / max(n_t - 1, 1))
        phi_min, phi_max = float(phi_src[0]), float(phi_src[-1])
        theta_grid = torch.as_tensor(phi_src, dtype=torch.float64)
        yy, xx = torch.meshgrid(
            torch.as_tensor(y_np, dtype=torch.float32),
            torch.as_tensor(x_np, dtype=torch.float32),
            indexing="ij",
        )
        z_sub = torch.as_tensor(z_np, dtype=torch.float32)
        base_idx = torch.arange(0, min(10, n_half), dtype=torch.long)
        den = torch.zeros((int(base_idx.numel()), int(z_sub.numel()), yy.shape[0], yy.shape[1]), dtype=torch.float32)
        for k in ks:
            th_idx = base_idx + k * n_half
            in_range = th_idx < n_theta
            if not bool(in_range.any()):
                continue
            valid_b = torch.nonzero(in_range, as_tuple=False).squeeze(-1)
            th_k = theta_grid[th_idx[valid_b]].to(torch.float32)
            ct, st = torch.cos(th_k)[:, None, None], torch.sin(th_k)[:, None, None]
            t_vox = -xx[None] * st + yy[None] * ct
            s_vox = xx[None] * ct + yy[None] * st
            beta_k = th_k[:, None, None] + torch.asin(torch.clamp(t_vox / sod, -0.9999, 0.9999))
            zs_k = z_intercept + turn_z * beta_k
            l_par = torch.sqrt(torch.clamp(sod * sod - t_vox * t_vox, min=1.0)) - s_vox
            w_k = (z_sub[None, :, None, None] - zs_k[:, None, :, :]) * (sdd / l_par[:, None, :, :])
            q_k = w_k.abs() / max(half_det_w, 1e-6)
            t_idx_f = (t_vox + t_max) / dt_mm
            w_idx_f = (w_k - w_min) / dw_mm
            valid_k = (
                (l_par[:, None] > 0.0)
                & ((beta_k >= phi_min) & (beta_k <= phi_max))[:, None]
                & (t_idx_f[:, None] >= 0.0)
                & (t_idx_f[:, None] <= float(n_t - 1))
                & (w_idx_f >= 0.0)
                & (w_idx_f <= float(int(geom_ord.detector_rows) - 1))
                & (q_k < 1.0)
            )
            taper = torch.cos(0.5 * math.pi * torch.clamp((q_k - 0.6) / 0.4, 0.0, 1.0))
            wq = torch.where(q_k <= 0.6, torch.ones_like(q_k), taper * taper)
            den[valid_b] += torch.where(valid_k, wq, torch.zeros_like(wq))
        return den

    den_all = _compute_den(range(n_k_max))
    den_pruned = _compute_den(active_ks)
    assert float((den_pruned - den_all).abs().max().item()) == 0.0


def test_wfbp_pruned_half_turns_are_provably_inactive_and_skip_work():
    """Verify every pruned WFBP half-turn has q_k > 1.0 everywhere and major work is skipped."""
    n_per_turn = 120
    n_half = n_per_turn // 2
    n_turns = 14
    n_views = n_per_turn * n_turns
    delta_s = 2.0 * math.pi / n_per_turn
    phi_src = 80.0 + np.arange(n_views, dtype=np.float64) * delta_s
    turn_z = 24.0 / (2.0 * math.pi)
    z_intercept = -160.0 - turn_z * 80.0
    sod, sdd = 595.0, 1085.6
    r_max = 220.0
    half_det_w = 25.0
    alpha_max = math.asin(r_max / sod)
    z_cone_margin = half_det_w * ((sod + r_max) / sdd) * 1.05 + 1e-3
    n_k_max = (n_views + n_half - 1) // n_half

    active = recon_wfbp.wfbp_active_half_turn_indices(
        z_sub_min=-10.0,
        z_sub_max=10.0,
        theta_grid_np=phi_src,
        n_half=n_half,
        n_k_max=n_k_max,
        b0=0,
        b1=24,
        z_intercept=z_intercept,
        turn_z=turn_z,
        alpha_max=alpha_max,
        z_cone_margin=z_cone_margin,
    )
    assert len(active) < n_k_max // 2
    pruned = set(range(n_k_max)) - set(active)
    assert len(pruned) > 0
    for k in pruned:
        s_idx = k * n_half
        e_idx = min(24 + k * n_half, n_views)
        ths = phi_src[s_idx:e_idx]
        zs_vals = np.concatenate([
            z_intercept + turn_z * (ths - alpha_max),
            z_intercept + turn_z * (ths + alpha_max),
        ])
        min_dz = min(float(np.min(np.abs(-10.0 - zs_vals))), float(np.min(np.abs(10.0 - zs_vals))))
        min_q = min_dz * (sdd / (sod + r_max)) / half_det_w
        assert min_q > 1.0


@pytest.mark.parametrize("pitch_sign", [1.0, -1.0])
@pytest.mark.parametrize("window", ["none", "hann"])
def test_wfbp_large_angle_float32_cancellation_envelope_is_conservative(pitch_sign: float, window: str):
    """Regression test: huge angle offset with narrow detector where z_intercept + turn_z*beta has float32 cancellation."""
    rng = np.random.default_rng(99)
    n_per_turn = 48
    n_turns = 2
    n_views = n_per_turn * n_turns
    n_rows, n_cols = 3, 33
    sod, sdd = 500.0, 900.0
    pitch = pitch_sign * 120.0
    delta_s = 2.0 * math.pi / n_per_turn
    phi_0 = 65032.532200722504
    source_pos = np.arange(n_views, dtype=np.float64) * delta_s
    gantry_mov = source_pos * (pitch / (2.0 * math.pi))
    z_beg = -60.18870162963867 if pitch_sign > 0 else 60.18870162963867
    dw = 0.15
    row_coords = (np.arange(n_rows, dtype=np.float64) - (n_rows - 1) / 2.0) * dw
    col_coords = np.linspace(-0.22, 0.22, n_cols, dtype=np.float64)
    du = float(col_coords[1] - col_coords[0])
    geom = SimpleNamespace(
        projections_per_2pi=n_per_turn,
        sod=sod,
        sdd=sdd,
        pitch_per_turn_orig=pitch,
        delta_s=delta_s,
        lambda_0=phi_0,
        gantry_begin_z=z_beg,
        source_pos=source_pos,
        gantry_movements=gantry_mov,
        col_coords=col_coords,
        row_coords=row_coords,
        detector_psize_u=du,
        detector_psize_w=dw,
        detector_cols=n_cols,
        detector_rows=n_rows,
        x_coord=np.array([0.0], dtype=np.float64),
        y_coord=np.array([0.0], dtype=np.float64),
        z_coord=np.array([-0.4375 if pitch_sign > 0 else 0.4375], dtype=np.float64),
    )
    sino = (1.0 + 0.25 * rng.standard_normal((n_views, n_rows, n_cols))).astype(np.float32)

    ref, mf_ref = recon_wfbp.reconstruct_stierstorfer_wfbp(
        sino, geom, device="cpu", q_param=0.6, window=window,
        z_chunk_size=1, theta_chunk_size=1, accelerated=False,
    )
    acc, mf_acc = recon_wfbp.reconstruct_stierstorfer_wfbp(
        sino, geom, device="cpu", q_param=0.6, window=window,
        z_chunk_size=1, theta_chunk_size=1, accelerated=True,
    )
    assert mf_acc == mf_ref
    assert float(np.max(np.abs(acc - ref))) <= 1e-6 * float(np.max(np.abs(ref))) + 1e-7
    assert _rel_l2(acc, ref) <= 1e-6

    low_ref, mf_lref = wfbp_lowmem.wfbp_reconstruct_lowmem(
        sino, geom, device="cpu", q_param=0.6, window=window,
        row_chunk_size=3, z_chunk_size=1, theta_chunk_size=1, accelerated=False,
    )
    low_acc, mf_lacc = wfbp_lowmem.wfbp_reconstruct_lowmem(
        sino, geom, device="cpu", q_param=0.6, window=window,
        row_chunk_size=3, z_chunk_size=1, theta_chunk_size=1, accelerated=True,
    )
    assert mf_lacc == mf_lref == mf_ref
    assert float(np.max(np.abs(low_acc - low_ref))) <= 1e-6 * float(np.max(np.abs(low_ref))) + 1e-7
    assert _rel_l2(low_acc, low_ref) <= 1e-6


@pytest.mark.parametrize("window", ["none", "hann"])
def test_wfbp_near_orbit_asin_amplification_envelope_is_conservative(window: str):
    """Regression test: voxel near source orbit (r/SOD ~= 0.999897) where float32 asin amplifies rounding."""
    rng = np.random.default_rng(99)
    n_per_turn = 48
    n_turns = 2
    n_views = n_per_turn * n_turns
    n_rows, n_cols = 3, 33
    sod, sdd = 500.00001525, 900.0
    pitch = 1200.0
    delta_s = 2.0 * math.pi / n_per_turn
    phi_0 = 0.40969806820843885
    source_pos = np.arange(n_views, dtype=np.float64) * delta_s
    gantry_mov = source_pos * (pitch / (2.0 * math.pi))
    z_beg = -297.2604212487024
    dw = 0.0005
    row_coords = (np.arange(n_rows, dtype=np.float64) - (n_rows - 1) / 2.0) * dw
    col_coords = np.linspace(-1.56, 1.56, n_cols, dtype=np.float64)
    du = float(col_coords[1] - col_coords[0])
    geom = SimpleNamespace(
        projections_per_2pi=n_per_turn,
        sod=sod,
        sdd=sdd,
        pitch_per_turn_orig=pitch,
        delta_s=delta_s,
        lambda_0=phi_0,
        gantry_begin_z=z_beg,
        source_pos=source_pos,
        gantry_movements=gantry_mov,
        col_coords=col_coords,
        row_coords=row_coords,
        detector_psize_u=du,
        detector_psize_w=dw,
        detector_cols=n_cols,
        detector_rows=n_rows,
        x_coord=np.array([-199.1456841605823], dtype=np.float64),
        y_coord=np.array([458.57332286727836], dtype=np.float64),
        z_coord=np.array([0.0], dtype=np.float64),
    )
    sino = (1.0 + 0.25 * rng.standard_normal((n_views, n_rows, n_cols))).astype(np.float32)

    ref, mf_ref = recon_wfbp.reconstruct_stierstorfer_wfbp(
        sino, geom, device="cpu", q_param=0.6, window=window,
        z_chunk_size=1, theta_chunk_size=1, fov_check_radius_mm=510.0, accelerated=False,
    )
    acc, mf_acc = recon_wfbp.reconstruct_stierstorfer_wfbp(
        sino, geom, device="cpu", q_param=0.6, window=window,
        z_chunk_size=1, theta_chunk_size=1, fov_check_radius_mm=510.0, accelerated=True,
    )
    assert float(np.max(np.abs(ref))) > 0.0
    assert mf_acc == mf_ref
    assert float(np.max(np.abs(acc - ref))) <= 1e-6 * float(np.max(np.abs(ref))) + 1e-7
    assert _rel_l2(acc, ref) <= 1e-6

    low_ref, mf_lref = wfbp_lowmem.wfbp_reconstruct_lowmem(
        sino, geom, device="cpu", q_param=0.6, window=window,
        row_chunk_size=3, z_chunk_size=1, theta_chunk_size=1, fov_check_radius_mm=510.0, accelerated=False,
    )
    low_acc, mf_lacc = wfbp_lowmem.wfbp_reconstruct_lowmem(
        sino, geom, device="cpu", q_param=0.6, window=window,
        row_chunk_size=3, z_chunk_size=1, theta_chunk_size=1, fov_check_radius_mm=510.0, accelerated=True,
    )
    assert mf_lacc == mf_lref == mf_ref
    assert float(np.max(np.abs(low_acc - low_ref))) <= 1e-6 * float(np.max(np.abs(low_ref))) + 1e-7
    assert _rel_l2(low_acc, low_ref) <= 1e-6


def test_acceleration_actually_skips_redundant_work_in_live_loops(monkeypatch):
    """Spy on live backprojection loops to confirm redundant work is actually skipped at runtime."""
    import KatNet.core.backprojection as bp_mod
    import torch.nn.functional as F

    sino, geom = _make_synthetic_helical_scan(
        n_turns=8, n_per_turn=48, n_z=12, z_span_mm=56.0, pitch=14.0,
    )
    g_filt = torch.from_numpy(sino)
    z_t = torch.as_tensor(geom.z_coord, dtype=torch.float32)

    # 1. Live Katsevich loop: count slice-views passed to backproject_chunk vs backproject_chunk_accelerated.
    kat_counts = {"ref": 0, "acc": 0}
    orig_ref = bp_mod.backproject_chunk
    orig_acc = bp_mod.backproject_chunk_accelerated

    def spy_ref(*args, **kwargs):
        g6 = kwargs["g6_subchunk"] if "g6_subchunk" in kwargs else args[0]
        zc = kwargs["z_chunk"] if "z_chunk" in kwargs else args[5]
        kat_counts["ref"] += int(g6.shape[0]) * int(zc.numel())
        return orig_ref(*args, **kwargs)

    def spy_acc(*args, **kwargs):
        g6 = kwargs["g6_subchunk"] if "g6_subchunk" in kwargs else args[0]
        zc = kwargs["z_chunk"] if "z_chunk" in kwargs else args[5]
        kat_counts["acc"] += int(g6.shape[0]) * int(zc.numel())
        return orig_acc(*args, **kwargs)

    monkeypatch.setattr(bp_mod, "backproject_chunk_accelerated", spy_acc)
    kwargs = _bp_common_kwargs(geom, z_t)
    katsevich_backproject(g_filt, backproject_lambda_chunk_size=8, backproject_fn=spy_ref, accelerated=False, **kwargs)
    katsevich_backproject(g_filt, backproject_lambda_chunk_size=8, accelerated=True, **kwargs)
    assert kat_counts["ref"] > 0 and kat_counts["acc"] > 0
    assert kat_counts["acc"] < 0.7 * kat_counts["ref"]

    # 2. Live Helical FDK loop: count total (view * slice) grid_sample rows evaluated.
    filt_cpu, u_flat, v_flat = recon_fdk.filter_all_projections(
        sino, geom, device=torch.device("cpu"), dtype=torch.float32,
        filter_name="ram-lak", view_chunk_size=64,
    )
    fdk_pixels = {"ref": 0, "acc": 0}
    orig_gs = F.grid_sample
    mode_tag = {"key": "ref"}

    def spy_gs(inp, grid, *args, **kwargs):
        fdk_pixels[mode_tag["key"]] += int(grid.shape[0]) * int(grid.shape[1]) * int(grid.shape[2])
        return orig_gs(inp, grid, *args, **kwargs)

    monkeypatch.setattr(recon_fdk.F, "grid_sample", spy_gs)
    mode_tag["key"] = "ref"
    recon_fdk.backproject_helical_fdk(
        filt_cpu, u_flat, v_flat, geom, device=torch.device("cpu"), dtype=torch.float32,
        z_chunk_size=12, view_chunk_size=8, accelerated=False,
    )
    mode_tag["key"] = "acc"
    recon_fdk.backproject_helical_fdk(
        filt_cpu, u_flat, v_flat, geom, device=torch.device("cpu"), dtype=torch.float32,
        z_chunk_size=12, view_chunk_size=8, accelerated=True,
    )
    assert fdk_pixels["ref"] > 0 and fdk_pixels["acc"] > 0
    assert fdk_pixels["acc"] < 0.6 * fdk_pixels["ref"]

    # 3. Live WFBP & low-memory WFBP loops: count actual half-turn loop body executions via torch.sin(th_k).
    # `torch.sin` is called exactly once per evaluated half-turn `k` inside Step C and nowhere else.
    orig_sin = torch.sin
    sin_counts = {"wfbp_ref": 0, "wfbp_acc": 0, "low_ref": 0, "low_acc": 0}
    sin_tag = {"key": "wfbp_ref"}

    def spy_sin(inp, *args, **kwargs):
        sin_counts[sin_tag["key"]] += 1
        return orig_sin(inp, *args, **kwargs)

    monkeypatch.setattr(recon_wfbp.torch, "sin", spy_sin)
    sin_tag["key"] = "wfbp_ref"
    recon_wfbp.reconstruct_stierstorfer_wfbp(
        sino, geom, window="none", z_chunk_size=6, theta_chunk_size=12, accelerated=False
    )
    sin_tag["key"] = "wfbp_acc"
    recon_wfbp.reconstruct_stierstorfer_wfbp(
        sino, geom, window="none", z_chunk_size=6, theta_chunk_size=12, accelerated=True
    )
    assert sin_counts["wfbp_ref"] > 0 and sin_counts["wfbp_acc"] < 0.65 * sin_counts["wfbp_ref"]

    monkeypatch.setattr(wfbp_lowmem.torch, "sin", spy_sin)
    sin_tag["key"] = "low_ref"
    wfbp_lowmem.wfbp_reconstruct_lowmem(
        sino, geom, window="none", row_chunk_size=6, z_chunk_size=6, theta_chunk_size=12, accelerated=False
    )
    sin_tag["key"] = "low_acc"
    wfbp_lowmem.wfbp_reconstruct_lowmem(
        sino, geom, window="none", row_chunk_size=6, z_chunk_size=6, theta_chunk_size=12, accelerated=True
    )
    assert sin_counts["low_ref"] > 0 and sin_counts["low_acc"] < 0.65 * sin_counts["low_ref"]


def test_explicit_fallbacks_preserve_semantics_and_log(caplog):
    """Unsupported or unsafe configurations fall back explicitly to standard unpruned execution."""
    sino, geom = _make_synthetic_helical_scan(n_turns=3, n_per_turn=48, n_z=4, z_span_mm=10.0)
    g_filt = torch.from_numpy(sino)
    z_t = torch.as_tensor(geom.z_coord, dtype=torch.float32)
    kwargs = _bp_common_kwargs(geom, z_t)

    # 1. Katsevich fallback for lambda_range_method='approx_pi_line' and 'td_window'.
    with caplog.at_level(logging.INFO):
        kw_approx = {**kwargs, "lambda_range_method": "approx_pi_line"}
        ref_a = katsevich_backproject(g_filt, backproject_lambda_chunk_size=12, accelerated=False, **kw_approx)
        acc_a = katsevich_backproject(g_filt, backproject_lambda_chunk_size=12, accelerated=True, **kw_approx)
    assert float((acc_a - ref_a).abs().max().item()) == 0.0
    assert any("falling back" in rec.message.lower() for rec in caplog.records)

    caplog.clear()
    td_mask = torch.ones((int(geom.detector_rows), int(geom.detector_cols)), dtype=torch.float32)
    with caplog.at_level(logging.INFO):
        kw_td = {**kwargs, "lambda_range_method": "td_window", "td_mask": td_mask}
        ref_t = katsevich_backproject(g_filt, backproject_lambda_chunk_size=12, accelerated=False, **kw_td)
        acc_t = katsevich_backproject(g_filt, backproject_lambda_chunk_size=12, accelerated=True, **kw_td)
    assert float((acc_t - ref_t).abs().max().item()) == 0.0
    assert any("falling back" in rec.message.lower() for rec in caplog.records)

    # 2. Katsevich fallback for custom backproject_fn.
    caplog.clear()
    called = {"count": 0}

    def custom_bp(**bp_kw):
        called["count"] += 1
        return backproject_chunk(**bp_kw)

    with caplog.at_level(logging.INFO):
        ref_c = katsevich_backproject(g_filt, backproject_lambda_chunk_size=16, backproject_fn=backproject_chunk, accelerated=False, **kwargs)
        acc_c = katsevich_backproject(g_filt, backproject_lambda_chunk_size=16, backproject_fn=custom_bp, accelerated=True, **kwargs)
    assert called["count"] > 0
    assert float((acc_c - ref_c).abs().max().item()) == 0.0
    assert any("custom backproject_fn" in rec.message for rec in caplog.records)

    # 3. WFBP fallback when voxel grid reaches/exceeds source orbit radius (r_max >= sod).
    caplog.clear()
    geom_wide = SimpleNamespace(**vars(geom))
    geom_wide.x_coord = np.linspace(-520.0, 520.0, 8, dtype=np.float32)
    geom_wide.y_coord = np.linspace(-520.0, 520.0, 8, dtype=np.float32)
    with caplog.at_level(logging.INFO):
        ref_w, mf_rw = recon_wfbp.reconstruct_stierstorfer_wfbp(
            sino, geom_wide, window="none", z_chunk_size=2, theta_chunk_size=12, accelerated=False
        )
        acc_w, mf_aw = recon_wfbp.reconstruct_stierstorfer_wfbp(
            sino, geom_wide, window="none", z_chunk_size=2, theta_chunk_size=12, accelerated=True
        )
    assert mf_aw == mf_rw
    assert float(np.max(np.abs(acc_w - ref_w))) == 0.0
    assert any("falling back" in rec.message.lower() for rec in caplog.records)

    # 3b. Helical FDK fallback when z coordinates contain non-finite values.
    caplog.clear()
    filt_cpu, u_flat, v_flat = recon_fdk.filter_all_projections(
        sino, geom, device=torch.device("cpu"), dtype=torch.float32,
        filter_name="ram-lak", view_chunk_size=32,
    )
    geom_nan = SimpleNamespace(**vars(geom))
    geom_nan.z_coord = np.array([float(geom.z_coord[0]), float("nan")], dtype=np.float32)
    with caplog.at_level(logging.INFO):
        ref_f = recon_fdk.backproject_helical_fdk(
            filt_cpu, u_flat, v_flat, geom_nan,
            device=torch.device("cpu"), dtype=torch.float32,
            z_chunk_size=2, view_chunk_size=16, accelerated=False,
        )
        acc_f = recon_fdk.backproject_helical_fdk(
            filt_cpu, u_flat, v_flat, geom_nan,
            device=torch.device("cpu"), dtype=torch.float32,
            z_chunk_size=2, view_chunk_size=16, accelerated=True,
        )
    assert torch.equal(torch.isnan(acc_f), torch.isnan(ref_f))
    finite_mask = torch.isfinite(ref_f)
    assert float((acc_f[finite_mask] - ref_f[finite_mask]).abs().max().item()) == 0.0
    assert any("falling back" in rec.message.lower() for rec in caplog.records)

    # 3c. Helical FDK fallback when source_pos (source angles) contains non-finite values.
    caplog.clear()
    geom_nan_ang = SimpleNamespace(**vars(geom))
    src_ang_nan = np.asarray(geom.source_pos, dtype=np.float32).copy()
    src_ang_nan[0] = float("nan")
    geom_nan_ang.source_pos = src_ang_nan
    with caplog.at_level(logging.INFO):
        ref_fa = recon_fdk.backproject_helical_fdk(
            filt_cpu, u_flat, v_flat, geom_nan_ang,
            device=torch.device("cpu"), dtype=torch.float32,
            z_chunk_size=2, view_chunk_size=16, accelerated=False,
        )
        acc_fa = recon_fdk.backproject_helical_fdk(
            filt_cpu, u_flat, v_flat, geom_nan_ang,
            device=torch.device("cpu"), dtype=torch.float32,
            z_chunk_size=2, view_chunk_size=16, accelerated=True,
        )
    assert torch.equal(torch.isnan(acc_fa), torch.isnan(ref_fa))
    finite_fa = torch.isfinite(ref_fa)
    if bool(finite_fa.any()):
        assert float((acc_fa[finite_fa] - ref_fa[finite_fa]).abs().max().item()) == 0.0
    assert any("falling back" in rec.message.lower() for rec in caplog.records)

    # 3d. Katsevich fallback when source_z contains non-finite values.
    caplog.clear()
    kw_nan_sz = dict(kwargs)
    bad_sz = kw_nan_sz["source_z"].clone()
    bad_sz[0] = float("nan")
    kw_nan_sz["source_z"] = bad_sz
    with caplog.at_level(logging.INFO):
        ref_ks = katsevich_backproject(g_filt, backproject_lambda_chunk_size=12, accelerated=False, **kw_nan_sz)
        acc_ks = katsevich_backproject(g_filt, backproject_lambda_chunk_size=12, accelerated=True, **kw_nan_sz)
    assert torch.equal(torch.isnan(acc_ks), torch.isnan(ref_ks))
    finite_ks = torch.isfinite(ref_ks)
    if bool(finite_ks.any()):
        assert float((acc_ks[finite_ks] - ref_ks[finite_ks]).abs().max().item()) == 0.0
    assert any("falling back" in rec.message.lower() for rec in caplog.records)

    # 3e. Katsevich fallback when PI-line solver returns non-finite bounds matches default (0.0 diff).
    import KatNet.core.backprojection as bp_mod
    caplog.clear()
    orig_find = bp_mod.find_lambda_range_by_pi_line

    def nan_piline_find(*args, **fkw):
        s_idx, e_idx, idx_obj = orig_find(*args, **fkw)
        s_b_bad = idx_obj.s_b_p.clone()
        s_b_bad[0, 0, 0] = float("nan")
        bad_idx = PiLineIndexTheta(
            idx_obj.theta_t,
            s_b_bad,
            idx_obj.s_t_p,
            step=float(idx_obj.step.item()) if fkw.get("exact_step") else None,
        )
        return s_idx, e_idx, bad_idx

    orig_bp_find = bp_mod.find_lambda_range_by_pi_line
    bp_mod.find_lambda_range_by_pi_line = nan_piline_find
    try:
        with caplog.at_level(logging.INFO):
            ref_np = katsevich_backproject(g_filt, backproject_lambda_chunk_size=12, accelerated=False, **kwargs)
            acc_np = katsevich_backproject(g_filt, backproject_lambda_chunk_size=12, accelerated=True, **kwargs)
    finally:
        bp_mod.find_lambda_range_by_pi_line = orig_bp_find
    assert torch.equal(torch.isnan(acc_np), torch.isnan(ref_np))
    finite_np = torch.isfinite(ref_np)
    assert float((acc_np[finite_np] - ref_np[finite_np]).abs().max().item()) == 0.0
    assert any("falling back" in rec.message.lower() for rec in caplog.records)

    # 3f. Helical FDK fallback on voxels at/outside source orbit (zero denominator boundary) and delta_s == 0.
    caplog.clear()
    geom_orbit = SimpleNamespace(**vars(geom))
    geom_orbit.x_coord = np.array([433.0126953125], dtype=np.float32)
    geom_orbit.y_coord = np.array([250.0], dtype=np.float32)
    geom_orbit.z_coord = np.array([float(geom.z_coord[0]), 60.0], dtype=np.float32)
    with caplog.at_level(logging.INFO):
        ref_fo = recon_fdk.backproject_helical_fdk(
            filt_cpu, u_flat, v_flat, geom_orbit,
            device=torch.device("cpu"), dtype=torch.float32,
            z_chunk_size=2, view_chunk_size=16, accelerated=False,
        )
        acc_fo = recon_fdk.backproject_helical_fdk(
            filt_cpu, u_flat, v_flat, geom_orbit,
            device=torch.device("cpu"), dtype=torch.float32,
            z_chunk_size=2, view_chunk_size=16, accelerated=True,
        )
    assert torch.equal(torch.isnan(acc_fo), torch.isnan(ref_fo))
    finite_fo = torch.isfinite(ref_fo)
    if bool(finite_fo.any()):
        assert float((acc_fo[finite_fo] - ref_fo[finite_fo]).abs().max().item()) == 0.0
    assert any("falling back" in rec.message.lower() for rec in caplog.records)

    caplog.clear()
    geom_zero_ds = SimpleNamespace(**vars(geom))
    geom_zero_ds.delta_s = np.float32(0.0)
    with caplog.at_level(logging.INFO):
        ref_fz = recon_fdk.backproject_helical_fdk(
            filt_cpu, u_flat, v_flat, geom_zero_ds,
            device=torch.device("cpu"), dtype=torch.float32,
            z_chunk_size=2, view_chunk_size=16, accelerated=False,
        )
        acc_fz = recon_fdk.backproject_helical_fdk(
            filt_cpu, u_flat, v_flat, geom_zero_ds,
            device=torch.device("cpu"), dtype=torch.float32,
            z_chunk_size=2, view_chunk_size=16, accelerated=True,
        )
    assert float((acc_fz - ref_fz).abs().max().item()) == 0.0
    assert any("falling back" in rec.message.lower() for rec in caplog.records)

    # 4. Non-bool accelerated argument is rejected cleanly across entry points.
    with pytest.raises(TypeError, match="accelerated"):
        KatNet(accelerated="true")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="accelerated"):
        katsevich_reconstruct_pipeline(g_filt, geom, accelerated=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="accelerated"):
        recon_wfbp.reconstruct_stierstorfer_wfbp(sino, geom, accelerated="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="accelerated"):
        recon_batch.prepare_case({"proj_folder": "p", "accelerated": "true"}, {})


def test_backproject_chunk_accelerated_exact_and_cli_flags(monkeypatch):
    """Verify hoisted chunk helper directly and confirm CLI/batch flags parse cleanly."""
    torch.manual_seed(3)
    B_lam, Bz, H, W = 4, 3, 10, 12
    rows, cols = 8, 16
    g6 = torch.randn((B_lam, rows, cols), dtype=torch.float32)
    idx_th = torch.rand((B_lam, H, W, Bz), dtype=torch.float32)
    x = torch.linspace(-60.0, 60.0, W)
    y = torch.linspace(-50.0, 50.0, H)
    z = torch.linspace(-8.0, 8.0, Bz)
    xg, yg = torch.meshgrid(x, y, indexing="xy")
    phi = torch.linspace(0.2, 0.5, B_lam)
    col_coords = np.linspace(-0.25, 0.25, cols, dtype=np.float32)
    row_coords = np.linspace(-15.0, 15.0, rows, dtype=np.float32)

    common = dict(
        g6_subchunk=g6,
        delta_s=0.01,
        index_theta_subchunk=idx_th,
        x_vox=xg.view(1, 1, H, W),
        y_vox=yg.view(1, 1, H, W),
        z_chunk=z,
        cos_phi=torch.cos(phi).view(-1, 1, 1, 1),
        sin_phi=torch.sin(phi).view(-1, 1, 1, 1),
        z_pos=torch.linspace(-1.0, 1.0, B_lam).view(-1, 1, 1, 1),
        detector_psize_u=float(col_coords[1] - col_coords[0]),
        detector_psize_w=float(row_coords[1] - row_coords[0]),
        detector_cols=cols,
        detector_rows=rows,
        sod=500.0,
        sdd=900.0,
        col_coords=col_coords,
        row_coords=row_coords,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    for mode in ("curve", "flat"):
        ref = backproject_chunk(detector_mode=mode, **common)
        acc = backproject_chunk_accelerated(detector_mode=mode, **common)
        assert float((acc - ref).abs().max().item()) == 0.0

    # CLI flags default False and enable with --accelerated.
    for mod in (recon_kat, recon_fdk, recon_wfbp):
        monkeypatch.setattr("sys.argv", ["prog", "--proj-folder", "p"])
        assert mod.parse_args().accelerated is False
        monkeypatch.setattr("sys.argv", ["prog", "--proj-folder", "p", "--accelerated"])
        assert mod.parse_args().accelerated is True

    _, _, batch_args = recon_batch.prepare_case(
        {"proj_folder": "p", "methods": ["katsevich", "fdk", "wfbp"], "accelerated": True}, {}
    )
    assert batch_args.accelerated is True

    # Flat-surface trajectory functional API smoke with accelerated=True.
    sino, geom = _make_synthetic_helical_scan(
        n_turns=3, n_per_turn=48, detector_mode="flat", n_rows=8, n_cols=24, n_z=4, n_xy=8,
    )
    angles64 = np.arange(geom.total_projs, dtype=np.float64) * float(geom.delta_s)
    z64 = angles64 * (float(geom.pitch_per_turn_orig) / (2.0 * math.pi))
    traj = helical_trajectory(angles64, z64, sod=float(geom.sod), sdd=float(geom.sdd))
    sino_uv = torch.from_numpy(sino).transpose(1, 2).contiguous()
    vol_flat_ref = katsevich(
        sino_uv, traj, (4, 8, 8), angles=angles64,
        detector_spacing=(float(geom.detector_psize_u), float(geom.detector_psize_w)),
        voxel_spacing=(3.0, 6.0, 6.0), isocenter=(0.0, 0.0, float(np.mean(z64))),
        detector_surface=flat_surface(), detector="flat",
        pitch=float(geom.pitch_per_turn_orig), window="none", z_chunk_size=4,
        accelerated=False,
    )
    vol_flat_acc = katsevich(
        sino_uv, traj, (4, 8, 8), angles=angles64,
        detector_spacing=(float(geom.detector_psize_u), float(geom.detector_psize_w)),
        voxel_spacing=(3.0, 6.0, 6.0), isocenter=(0.0, 0.0, float(np.mean(z64))),
        detector_surface=flat_surface(), detector="flat",
        pitch=float(geom.pitch_per_turn_orig), window="none", z_chunk_size=4,
        accelerated=True,
    )
    assert float((vol_flat_acc - vol_flat_ref).abs().max().item()) <= 1e-4 * float(vol_flat_ref.abs().max().item()) + 1e-6
