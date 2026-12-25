"""Property tests and bug-regression suite for the unified KatNet.core kernel.

Every bug fixed during the Mobius core unification is locked here so it cannot
regress, alongside geometric invariants, linearity, and autograd checks.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from KatNet import (
    KatsevichPlan,
    cylindrical_surface,
    flat_surface,
    helical_trajectory,
    katsevich,
)
from KatNet.core.backprojection import backproject_chunk, katsevich_backproject
from KatNet.core.filtering import (
    SlidingFilteredCache,
    cf1_derivative_curve,
    cf1_derivative_flat,
    cf345_filter,
)
from KatNet.core.pi_line import PiLineIndexTheta, find_lambda_range_by_pi_line
from KatNet.core.plan import build_cf5_gather_table, build_wk_index_map
from KatNet.core.windows import build_frequency_window

try:
    from tests.phantom import WATER_MU, analytic_projections, sphere, water_cylinder
except ModuleNotFoundError:
    from phantom import WATER_MU, analytic_projections, sphere, water_cylinder


def _make_scan_and_pixels(
    *,
    mode: str = "curve",
    sod: float = 570.0,
    sdd: float = 1040.0,
    u_cols: int = 128,
    v_rows: int = 24,
    du_mm: float = 3.0,
    dv_mm: float = 4.0,
    n_views: int = 480,
    turns: float = 2.0,
    pitch: float = 40.0,
    reverse_angles: bool = False,
):
    angles = -np.pi * turns + np.arange(n_views) * (2.0 * np.pi * turns) / n_views
    if reverse_angles:
        angles = angles[::-1].copy()
    z = pitch * angles / (2.0 * np.pi)
    traj = helical_trajectory(angles, z, sod=sod, sdd=sdd)
    src = traj[0].numpy().astype(np.float64)
    a = np.asarray(angles, dtype=np.float64)
    tangent = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], axis=1)
    inward = np.stack([-np.cos(a), -np.sin(a), np.zeros_like(a)], axis=1)
    vhat = np.stack([np.zeros_like(a), np.zeros_like(a), np.ones_like(a)], axis=1)
    w = (np.arange(v_rows) + 0.5 - v_rows / 2.0) * dv_mm
    if mode == "curve":
        gamma = (np.arange(u_cols) + 0.5 - u_cols / 2.0) * (du_mm / sdd)
        G, W = np.meshgrid(gamma, w, indexing="ij")
        pix = (
            src[:, None, None, :]
            + sdd * np.sin(G)[None, :, :, None] * tangent[:, None, None, :]
            + sdd * np.cos(G)[None, :, :, None] * inward[:, None, None, :]
            + W[None, :, :, None] * vhat[:, None, None, :]
        )
        surface = cylindrical_surface(sdd)
    else:
        u = (np.arange(u_cols) + 0.5 - u_cols / 2.0) * du_mm
        Um, W = np.meshgrid(u, w, indexing="ij")
        pix = (
            src[:, None, None, :]
            + sdd * inward[:, None, None, :]
            + Um[None, :, :, None] * tangent[:, None, None, :]
            + W[None, :, :, None] * vhat[:, None, None, :]
        )
        surface = flat_surface()
    return traj, angles, src, pix, surface


# ---------------------------------------------------------------------------
# BUG-1: psi = 0 singularity & exact row-center mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["curve", "flat"])
@pytest.mark.parametrize("pitch", [34.43, -34.43])
def test_wk_index_map_psi_zero_continuity_and_row_center(mode: str, pitch: float):
    sod, sdd = 595.0, 1085.6
    rows, cols = 64, 128
    dw = 1.0947
    du = 1.2858 / sdd if mode == "curve" else 1.2858
    col_coords = (np.arange(cols) + 0.5 - cols / 2.0) * du
    row_coords = (np.arange(rows) + 0.5 - rows / 2.0) * dw
    eps = 1e-3
    psi = np.array([-eps, 0.0, +eps]) * (1.0 if pitch > 0 else -1.0)

    wk = build_wk_index_map(
        mode, col_coords, psi, sdd, sod, pitch, dw, rows, cols,
        row_coords=row_coords, dtype=torch.float64,
    )
    # Continuity through psi = 0: mid value equals average of +-eps to O(eps^2).
    interp_zero = 0.5 * (wk[0] + wk[2])
    assert torch.allclose(wk[1], interp_zero, atol=1e-5)

    # Exact symmetry: at col=0, psi=0 sits at true detector center 0.5*(rows - 1).
    wk_zero_col = build_wk_index_map(
        mode, np.array([0.0]), np.array([0.0]), sdd, sod, pitch, dw, rows, 1,
        row_coords=row_coords, dtype=torch.float64,
    )
    assert float(wk_zero_col[0, 0]) == pytest.approx(0.5 * (rows - 1), abs=1e-12)

    # Off-center row_coords shifts row indices consistently.
    shifted_rows = row_coords + 2.5 * dw
    wk_shifted = build_wk_index_map(
        mode, col_coords, psi, sdd, sod, pitch, dw, rows, cols,
        row_coords=shifted_rows, dtype=torch.float64,
    )
    assert torch.allclose(wk_shifted, wk - 2.5, atol=1e-10)


@pytest.mark.parametrize("mode", ["curve", "flat"])
@pytest.mark.parametrize("pitch", [34.43, -34.43])
def test_plan_enforces_invariants_and_builds_cleanly(mode: str, pitch: float):
    sod, sdd = 595.0, 1085.6
    rows, cols = 64, 736
    dw = 1.0947
    du = 1.2858 / sdd if mode == "curve" else 1.2858
    col_coords = (np.arange(cols) + 0.5 - cols / 2.0) * du
    row_coords = (np.arange(rows) + 0.5 - rows / 2.0) * dw
    plan = KatsevichPlan.from_geometry(
        detector_mode=mode, col_coords=col_coords, row_coords=row_coords,
        detector_psize_u=du, detector_psize_w=dw, sod=sod, sdd=sdd,
        pitch_per_turn=pitch, window="shepp-logan",
    )
    assert plan.hilbert_matrix is not None
    assert torch.isfinite(plan.wk_index_map_cf5).all()
    assert torch.isfinite(plan.cf5_table.weight).all()

    # Reversed psi_list violating pitch ordering must be rejected at construction.
    with pytest.raises(ValueError, match="strictly monotonic"):
        KatsevichPlan.from_geometry(
            detector_mode=mode, col_coords=col_coords, row_coords=row_coords,
            detector_psize_u=du, detector_psize_w=dw, sod=sod, sdd=sdd,
            pitch_per_turn=pitch, psi_list=plan.psi_list.flip(0),
        )
    # Non-increasing col_coords must be rejected.
    with pytest.raises(ValueError, match="strictly increasing"):
        KatsevichPlan.from_geometry(
            detector_mode=mode, col_coords=col_coords[::-1], row_coords=row_coords,
            detector_psize_u=du, detector_psize_w=dw, sod=sod, sdd=sdd,
            pitch_per_turn=pitch,
        )


# ---------------------------------------------------------------------------
# BUG-11: CF5 high-fan-angle fold-back immunity
# ---------------------------------------------------------------------------


def test_cf5_gather_table_ignores_high_fan_foldback():
    sod, sdd, pitch = 595.0, 1085.6, 34.43
    rows, cols = 64, 736
    du, dw = 1.2858 / sdd, 1.0947
    col_coords = (np.arange(cols) + 0.5 - cols / 2.0) * du
    row_coords = (np.arange(rows) + 0.5 - rows / 2.0) * dw
    plan = KatsevichPlan.from_geometry(
        detector_mode="curve", col_coords=col_coords, row_coords=row_coords,
        detector_psize_u=du, detector_psize_w=dw, sod=sod, sdd=sdd,
        pitch_per_turn=pitch, dtype=torch.float64,
    )
    # Confirm high-fan fold-back actually exists in raw wk_index_map_cf5.
    assert bool(((plan.wk_index_map_cf5[1:] - plan.wk_index_map_cf5[:-1]) < 0).any())

    # Feed g4(psi, u) = wk_index_map_cf5(psi, u): exact backward rebinning must
    # invert the map and recover the exact row index r on every valid TD pixel.
    g4 = plan.wk_index_map_cf5.unsqueeze(0)  # (1, n_psi, n_cols)
    out = plan.cf5_table.apply(g4, col_chunk=128)[0]  # (n_rows, n_cols)
    expected = torch.arange(rows, dtype=torch.float64)[:, None].expand(rows, cols)
    valid = plan.cf5_table.valid_mask.T  # (n_rows, n_cols)
    assert bool(valid.any())
    assert torch.allclose(out[valid], expected[valid], atol=1e-10)
    assert torch.equal(out[~valid], torch.zeros_like(out[~valid]))


# ---------------------------------------------------------------------------
# BUG-2: Canonical (D, H, W) layout on non-square volumes (curve & flat)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["curve", "flat"])
def test_non_square_volume_centroid_curve_and_flat(mode: str):
    traj, angles, src, pix, surface = _make_scan_and_pixels(mode=mode)
    truth = (12.0, -7.0, 3.0)
    sino = torch.from_numpy(
        analytic_projections(src, pix, [sphere(*truth, 6.0, 1000.0)]).astype(np.float32)
    )
    vol_shape = (12, 24, 36)  # D != H != W
    spacing = (1.5, 1.5, 1.5)
    recon = katsevich(
        sino, traj, vol_shape, angles=angles,
        detector_spacing=(3.0, 4.0), voxel_spacing=spacing,
        detector_surface=surface, detector=mode, pitch=40.0,
        window="ram-lak", z_chunk_size=4,
    )
    assert recon.shape == vol_shape
    assert torch.isfinite(recon).all()

    D, H, W = vol_shape
    x = (np.arange(W) + 0.5 - W / 2.0) * spacing[2]
    y = (np.arange(H) + 0.5 - H / 2.0) * spacing[1]
    z = (np.arange(D) + 0.5 - D / 2.0) * spacing[0]
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    wt = np.clip(recon.numpy(), 0.0, None)
    wt = np.where(wt > 0.3 * wt.max(), wt, 0.0)
    cx = float((wt * X).sum() / wt.sum())
    cy = float((wt * Y).sum() / wt.sum())
    cz = float((wt * Z).sum() / wt.sum())
    assert abs(cx - truth[0]) < 0.25
    assert abs(cy - truth[1]) < 0.25
    assert abs(cz - truth[2]) < 0.25


# ---------------------------------------------------------------------------
# BUG-3: Exact PI-line weight integral conservation & order independence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step", [0.05, -0.05, 0.013, -0.013])
def test_pi_line_weights_integral_conservation_and_order_independence(step: float):
    n = 300
    theta = torch.arange(n, dtype=torch.float64) * step + (0.0 if step > 0 else -n * step)
    lo_bound = float(theta.min().item()) + 2.0 * abs(step)
    hi_bound = float(theta.max().item()) - 2.0 * abs(step)

    rng = np.random.default_rng(42)
    s_b = torch.from_numpy(rng.uniform(lo_bound, 0.5 * (lo_bound + hi_bound), size=(4, 5, 3)))
    s_t = torch.from_numpy(rng.uniform(0.5 * (lo_bound + hi_bound), hi_bound, size=(4, 5, 3)))
    # Also test a sub-step interval strictly inside one Voronoi cell.
    s_b[0, 0, 0] = lo_bound + 0.1 * abs(step)
    s_t[0, 0, 0] = lo_bound + 0.6 * abs(step)

    w_obj = PiLineIndexTheta(theta, s_b, s_t)
    weights = w_obj[:]
    assert weights.shape == (n, 4, 5, 3)
    assert float(weights.min()) >= 0.0 and float(weights.max()) <= 1.0
    integral = weights.sum(dim=0) * abs(step)
    assert torch.allclose(integral, s_t - s_b, atol=1e-12)

    # Order independence: flipping theta_t reverses weights along axis 0.
    w_rev = PiLineIndexTheta(torch.flip(theta, dims=[0]), s_b, s_t)[:]
    assert torch.allclose(weights, torch.flip(w_rev, dims=[0]), atol=1e-12)


@pytest.mark.parametrize(
    "mode,lambda_range,pitch,reverse_angles",
    [
        ("curve", "pi_line", 40.0, False),
        ("curve", "pi_line", 40.0, True),
        ("curve", "pi_line", -40.0, False),
        ("curve", "pi_line", -40.0, True),
        ("curve", "approx_pi_line", 40.0, False),
        ("curve", "td_window", 40.0, False),
        ("flat", "pi_line", 40.0, False),
        ("flat", "pi_line", -40.0, True),
        ("flat", "td_window", 40.0, False),
    ],
)
def test_water_cylinder_hu_accuracy_all_modes(
    mode: str, lambda_range: str, pitch: float, reverse_angles: bool
):
    traj, angles, src, pix, surface = _make_scan_and_pixels(
        mode=mode, pitch=pitch, reverse_angles=reverse_angles
    )
    sino = torch.from_numpy(
        analytic_projections(src, pix, [water_cylinder(40.0, 60.0)]).astype(np.float32)
    )
    recon = katsevich(
        sino, traj, (4, 16, 16), angles=angles,
        detector_spacing=(3.0, 4.0), voxel_spacing=(2.0, 2.0, 2.0),
        detector_surface=surface, detector=mode, pitch=pitch,
        window="ram-lak", lambda_range=lambda_range, z_chunk_size=4,
    )
    mu_mean = float(recon[:, 4:12, 4:12].mean())
    hu_err = 1000.0 * (mu_mean - WATER_MU) / WATER_MU
    assert abs(hu_err) < 3.0, f"{mode}/{lambda_range}/pitch={pitch}/rev={reverse_angles}: HU err {hu_err:+.2f}"


# ---------------------------------------------------------------------------
# BUG-4: Exact 2x2x2 flat-panel CF1 derivative stencil (Noo eq. 40)
# ---------------------------------------------------------------------------


def test_cf1_flat_exact_linear_derivatives():
    views, n_w, n_u = 6, 10, 12
    ds, du, dw, sdd = 0.05, 2.0, 3.0, 1000.0
    lam = torch.arange(views, dtype=torch.float64) * ds
    col = (torch.arange(n_u, dtype=torch.float64) - (n_u - 1) / 2.0) * du
    row = (torch.arange(n_w, dtype=torch.float64) - (n_w - 1) / 2.0) * dw

    a, b, c = 1.7, -0.4, 0.9
    L, W, U = torch.meshgrid(lam, row, col, indexing="ij")
    sino = a * L + b * W + c * U

    g1 = cf1_derivative_flat(sino, ds, du, dw, col, row, sdd)
    cf1_u = (col + 0.5 * du)[None, :]
    cf1_w = (row + 0.5 * dw)[:, None]
    expected_2d = (
        a + c * ((cf1_u.pow(2) + sdd ** 2) / sdd) + b * (cf1_w * cf1_u / sdd)
    ) * (sdd / torch.sqrt(sdd ** 2 + cf1_w.pow(2) + cf1_u.pow(2)))
    assert torch.allclose(
        g1[:-1, :-1, :-1],
        expected_2d[:-1, :-1].unsqueeze(0).expand(views - 1, -1, -1),
        atol=1e-10,
    )
    # Replicate boundary extension keeps constant non-zero projections spike-free (identically 0).
    g1_const = cf1_derivative_flat(torch.full_like(sino, 7.25), ds, du, dw, col, row, sdd)
    assert float(g1_const.abs().max()) < 1e-12
    # Singleton view does not crash and returns zeros.
    g1_single = cf1_derivative_flat(sino[:1], ds, du, dw, col, row, sdd)
    assert g1_single.shape == (1, n_w, n_u) and float(g1_single.abs().max()) == 0.0


# ---------------------------------------------------------------------------
# BUG-6/7/8/9: All frequency windows valid, symmetric, and exact
# ---------------------------------------------------------------------------


ALL_WINDOWS = [
    "none", "ram-lak", "shepp-logan", "cosine", "hamming", "hann", "tukey",
    "lanczos", "triangular", "gaussian", "bartlett-hann", "blackman", "nuttall",
    "blackman-harris", "blackman-nuttall", "flat-top", "kaiser", "parzen",
    "high-pass-hann", "high-pass-hann-03", "high-pass-cosine",
    "high-pass-step", "high-shelf-05", "high-pass-step-05-gain-04",
    "low-pass-step", "low-shelf-04", "low-pass-step-05-gain-04",
    "band-pass-hann", "band-pass-hann-06", "band-pass-cosine", "band-pass-cosine-04",
]


@pytest.mark.parametrize("name", ALL_WINDOWS)
def test_all_frequency_windows_valid_and_symmetric(name: str):
    length = 127  # odd length 2L - 1 used by CF4
    w = build_frequency_window(name, length, dtype=torch.float64, device=torch.device("cpu"))
    assert w.shape == (length,)
    assert torch.isfinite(w).all()
    assert float(w.min()) >= 0.0
    # Even symmetry in FFT order: W[k] == W[N - k] for k = 1 .. (N-1)//2.
    half = (length - 1) // 2
    assert torch.allclose(w[1 : 1 + half], torch.flip(w[length - half :], dims=[0]), atol=1e-12)


def test_fixed_window_formulas_exact_values():
    length = 101
    # Centered coordinates x = linspace(-1, 1, 101), index 50 is x = 0 (DC -> fft index 0).
    for name in ("flat-top", "parzen"):
        w = build_frequency_window(name, length, dtype=torch.float64, device=torch.device("cpu"))
        assert float(w[0]) == pytest.approx(1.0, abs=1e-6)
    # Parzen at |x| = 0.75 (length=9 -> x=[-1,-0.75,-0.5,-0.25,0,0.25,0.5,0.75,1])
    w_parzen = build_frequency_window("parzen", 9, dtype=torch.float64, device=torch.device("cpu"))
    centered = torch.fft.fftshift(w_parzen)
    # At |x| = 0.75: 2*(1 - 0.75)^3 = 2 * 0.015625 = 0.03125
    assert float(centered[1]) == pytest.approx(0.03125, abs=1e-12)
    assert float(centered[7]) == pytest.approx(0.03125, abs=1e-12)
    # Band-pass Hann & Cosine peak at characteristic frequency and vanish at DC and Nyquist.
    for name in ("band-pass-hann-05", "band-pass-cosine-05"):
        w = build_frequency_window(name, 9, dtype=torch.float64, device=torch.device("cpu"))
        c = torch.fft.fftshift(w)
        assert float(c[4]) == pytest.approx(0.0, abs=1e-12)  # DC
        assert float(c[0]) == pytest.approx(0.0, abs=1e-12)  # Nyquist
        assert float(c[2]) == pytest.approx(1.0, abs=1e-12)  # peak at |x| = 0.5
        assert float(c[6]) == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# BUG-10: Out-of-detector rays strictly masked to zero (no clamp smear)
# ---------------------------------------------------------------------------


def test_backproject_chunk_masks_out_of_detector_rays():
    device, dtype = torch.device("cpu"), torch.float32
    rows, cols = 8, 8
    g6 = torch.ones((2, rows, cols), dtype=dtype, device=device) * 5.0
    index_theta = torch.ones((2, 2, 2, 1), dtype=dtype, device=device)
    # Tiny detector near origin, voxels shifted far off-axis in z so w_idx >> rows - 1.
    col_coords = np.linspace(-0.05, 0.05, cols, dtype=np.float32)
    row_coords = np.linspace(-5.0, 5.0, rows, dtype=np.float32)
    x = torch.tensor([0.0, 1.0], dtype=dtype)
    y = torch.tensor([0.0, 1.0], dtype=dtype)
    x_grid, y_grid = torch.meshgrid(x, y, indexing="xy")
    out = backproject_chunk(
        g6_subchunk=g6,
        delta_s=0.1,
        index_theta_subchunk=index_theta,
        x_vox=x_grid.view(1, 1, 2, 2),
        y_vox=y_grid.view(1, 1, 2, 2),
        z_chunk=torch.tensor([200.0], dtype=dtype),  # far outside row_coords [-5, 5]
        cos_phi=torch.ones((2, 1, 1, 1), dtype=dtype),
        sin_phi=torch.zeros((2, 1, 1, 1), dtype=dtype),
        z_pos=torch.zeros((2, 1, 1, 1), dtype=dtype),
        detector_mode="curve",
        detector_psize_u=float(col_coords[1] - col_coords[0]),
        detector_psize_w=float(row_coords[1] - row_coords[0]),
        detector_cols=cols,
        detector_rows=rows,
        sod=500.0,
        sdd=1000.0,
        col_coords=col_coords,
        row_coords=row_coords,
        device=device,
        dtype=dtype,
    )
    assert torch.equal(out, torch.zeros_like(out))


# ---------------------------------------------------------------------------
# Explicit invariants, linearity, caching, and callable-window autograd
# ---------------------------------------------------------------------------


def test_pi_line_rejects_out_of_scan_z_and_outside_source_cylinder():
    theta_all = torch.linspace(0.0, 4.0 * math.pi, 100)
    x = torch.tensor([-10.0, 10.0])
    y = torch.tensor([-10.0, 10.0])
    # z far outside helix z range must raise instead of returning silent zeros.
    with pytest.raises(ValueError, match="fewer than 2 views"):
        find_lambda_range_by_pi_line(
            x=x, y=y, z=torch.tensor([5000.0]),
            h=40.0 / (2.0 * math.pi * 500.0), R=500.0,
            delta_s=float(theta_all[1] - theta_all[0]),
            lambda_0=0.0, theta_all=theta_all, total_projs=100,
        )
    # Voxels at or outside source cylinder R must raise.
    with pytest.raises(ValueError, match="outside the source radius"):
        find_lambda_range_by_pi_line(
            x=torch.tensor([500.0]), y=torch.tensor([0.0]), z=torch.tensor([5.0]),
            h=40.0 / (2.0 * math.pi * 500.0), R=500.0,
            delta_s=float(theta_all[1] - theta_all[0]),
            lambda_0=0.0, theta_all=theta_all, total_projs=100,
        )


def test_sliding_filtered_cache_filters_each_view_at_most_once():
    data = torch.arange(100, dtype=torch.float32).view(100, 1, 1) * 3.0 + 1.0
    cache = SlidingFilteredCache(lambda s, e: data[s:e].clone())

    # Monotonic ascending sweep with heavy overlap (like z_chunk_size = 1).
    for start in range(10, 40, 3):
        out = cache(start, start + 30)
        assert torch.equal(out, data[start : start + 30])
    # Total unique views spanned: [10, 67) -> 57 views.
    assert cache.filtered_views_count == 57

    # Monotonic descending sweep.
    cache_desc = SlidingFilteredCache(lambda s, e: data[s:e].clone())
    for start in range(50, 20, -4):
        out = cache_desc(start, start + 25)
        assert torch.equal(out, data[start : start + 25])
    # Unique views spanned: [22, 75) -> 53 views.
    assert cache_desc.filtered_views_count == 53


def test_operator_linearity_and_z_chunk_invariance():
    traj, angles, src, pix, surface = _make_scan_and_pixels(
        u_cols=48, v_rows=8, du_mm=14.0, dv_mm=12.0, n_views=240, pitch=64.0
    )
    g1 = torch.from_numpy(
        analytic_projections(src, pix, [water_cylinder(14.0, 14.0)]).astype(np.float32)
    )
    g2 = torch.from_numpy(
        analytic_projections(src, pix, [sphere(4.0, -3.0, 1.0, 4.0, 500.0)]).astype(np.float32)
    )
    kw = dict(
        angles=angles, detector_spacing=(14.0, 12.0), voxel_spacing=(2.0, 2.0, 2.0),
        detector_surface=surface, pitch=64.0, window="shepp-logan",
    )
    a, b = 1.3, -0.7
    r1 = katsevich(g1, traj, (6, 12, 16), z_chunk_size=1, **kw)
    r2 = katsevich(g2, traj, (6, 12, 16), z_chunk_size=1, **kw)
    rc = katsevich(a * g1 + b * g2, traj, (6, 12, 16), z_chunk_size=6, **kw)
    assert torch.allclose(rc, a * r1 + b * r2, rtol=1e-4, atol=1e-6)


def test_callable_window_autograd_finite_difference():
    traj, angles, src, pix, surface = _make_scan_and_pixels(
        u_cols=32, v_rows=8, du_mm=18.0, dv_mm=12.0, n_views=180, pitch=64.0
    )
    sino = torch.from_numpy(
        analytic_projections(src, pix, [water_cylinder(14.0, 14.0)]).astype(np.float32)
    )
    alpha = torch.tensor(0.35, dtype=torch.float32, requires_grad=True)

    def run(param: torch.Tensor) -> torch.Tensor:
        def win(length: int, device=None, dtype=None) -> torch.Tensor:
            freqs = torch.abs(torch.fft.fftfreq(length, device=device, dtype=dtype)) * 2.0
            return 1.0 - param.to(device=device, dtype=dtype) * freqs.square()

        vol = katsevich(
            sino, traj, (4, 8, 10), angles=angles,
            detector_spacing=(18.0, 12.0), voxel_spacing=(2.0, 2.0, 2.0),
            detector_surface=surface, pitch=64.0, window=win, z_chunk_size=2,
        )
        return (vol * vol).sum()

    loss = run(alpha)
    (grad_auto,) = torch.autograd.grad(loss, alpha)
    assert torch.isfinite(grad_auto) and abs(float(grad_auto)) > 0.0
    eps = 1e-3
    with torch.no_grad():
        fd = (run(alpha + eps) - run(alpha - eps)) / (2.0 * eps)
    assert abs(float(grad_auto - fd)) < 1e-2 * max(abs(float(grad_auto)), abs(float(fd)), 1e-8)


def test_coordinate_tensors_never_call_numpy():
    """Regression for CUDA crash: passing requires_grad=True tensors (which fail np.asarray
    just like CUDA tensors) through every kernel stage must succeed without touching NumPy."""
    torch.manual_seed(0)
    rows, cols, views = 8, 16, 12
    du_c, du_f, dw = 0.02, 10.0, 10.0
    sod, sdd, pitch = 570.0, 1040.0, 40.0
    col_c = ((torch.arange(cols, dtype=torch.float32) + 0.5 - cols / 2.0) * du_c).requires_grad_(True)
    col_f = ((torch.arange(cols, dtype=torch.float32) + 0.5 - cols / 2.0) * du_f).requires_grad_(True)
    row_t = ((torch.arange(rows, dtype=torch.float32) + 0.5 - rows / 2.0) * dw).requires_grad_(True)
    sino = torch.randn(views, rows, cols, dtype=torch.float32)

    plan_c = KatsevichPlan.from_geometry(
        detector_mode="curve", col_coords=col_c, row_coords=row_t,
        detector_psize_u=du_c, detector_psize_w=dw, sod=sod, sdd=sdd, pitch_per_turn=pitch,
    )
    g1_c = cf1_derivative_curve(sino, 0.05, du_c, row_t, sdd)
    g6_plan = cf345_filter(g1_c, plan=plan_c)
    g6_noplan = cf345_filter(
        g1_c,
        detector_mode="curve",
        wk_index_map_cf3=plan_c.wk_index_map_cf3,
        wk_index_map_cf5=plan_c.wk_index_map_cf5,
        col_coords_cf4=plan_c.cf1_col_coords.clone().requires_grad_(True),
        col_coords_cf6=col_c,
    )
    assert torch.allclose(g6_plan, g6_noplan, rtol=1e-5, atol=1e-4)

    g1_f = cf1_derivative_flat(sino, 0.05, du_f, dw, col_f, row_t, sdd)
    assert torch.isfinite(g1_f).all()

    x = torch.linspace(-5.0, 5.0, 4)
    y = torch.linspace(-5.0, 5.0, 3)
    xg, yg = torch.meshgrid(x, y, indexing="xy")
    out = backproject_chunk(
        g6_subchunk=g6_plan[:2],
        delta_s=0.05,
        index_theta_subchunk=torch.ones((2, 3, 4, 2)),
        x_vox=xg.view(1, 1, 3, 4),
        y_vox=yg.view(1, 1, 3, 4),
        z_chunk=torch.tensor([-1.0, 1.0]),
        cos_phi=torch.ones((2, 1, 1, 1)),
        sin_phi=torch.zeros((2, 1, 1, 1)),
        z_pos=torch.zeros((2, 1, 1, 1)),
        detector_mode="curve",
        detector_psize_u=du_c,
        detector_psize_w=dw,
        detector_cols=cols,
        detector_rows=rows,
        sod=sod,
        sdd=sdd,
        col_coords=col_c,
        row_coords=row_t,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert out.shape == (2, 3, 4) and torch.isfinite(out).all()


def test_hilbert_adapter_does_not_swallow_internal_typeerror():
    rows, cols = 8, 12
    du, dw = 0.02, 10.0
    col_c = (np.arange(cols) + 0.5 - cols / 2.0) * du
    row_c = (np.arange(rows) + 0.5 - rows / 2.0) * dw
    plan = KatsevichPlan.from_geometry(
        detector_mode="curve", col_coords=col_c, row_coords=row_c,
        detector_psize_u=du, detector_psize_w=dw, sod=570.0, sdd=1040.0, pitch_per_turn=40.0,
    )
    g1 = torch.randn(2, rows, cols)

    def broken_two_arg_adapter(g3, g4):
        raise TypeError("real bug inside two-arg adapter")

    with pytest.raises(TypeError, match="real bug inside two-arg adapter"):
        cf345_filter(g1, plan=plan, hilbert_adapter=broken_two_arg_adapter)

    # Single-arg lambda and single-arg nn.Module adapters both work cleanly.
    ref = cf345_filter(g1, plan=plan)
    out = cf345_filter(g1, plan=plan, hilbert_adapter=lambda g4: g4 * 2.0)
    assert torch.allclose(out, 2.0 * ref, atol=1e-5)

    class OneArgModuleAdapter(torch.nn.Module):
        def forward(self, g4):
            return g4 * 3.0

    class TwoArgModuleAdapter(torch.nn.Module):
        def forward(self, g3, g4):
            assert g3.shape == g4.shape
            return g4 * 0.5

    class BrokenTwoArgModuleAdapter(torch.nn.Module):
        def forward(self, g3, g4):
            raise TypeError("inner module bug")

    assert torch.allclose(cf345_filter(g1, plan=plan, hilbert_adapter=OneArgModuleAdapter()), 3.0 * ref, atol=1e-5)
    assert torch.allclose(cf345_filter(g1, plan=plan, hilbert_adapter=TwoArgModuleAdapter()), 0.5 * ref, atol=1e-5)
    with pytest.raises(TypeError, match="inner module bug"):
        cf345_filter(g1, plan=plan, hilbert_adapter=BrokenTwoArgModuleAdapter())


# ---------------------------------------------------------------------------
# CF1 half-step source_z alignment & opt-in bicubic high-pitch sharpness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reverse_angles", [False, True])
def test_backprojection_cf1_halfstep_z_centering(reverse_angles: bool):
    """Thin axial disc at z=0 must reconstruct centered at z=0 under high-pitch sparse views."""
    traj, angles, src, pix, surface = _make_scan_and_pixels(
        mode="curve",
        sod=595.0,
        sdd=1085.6,
        u_cols=64,
        v_rows=96,
        du_mm=4.4 * (1085.6 / 595.0),
        dv_mm=1.2 * (1085.6 / 595.0),
        n_views=192,
        turns=2.0,
        pitch=115.2,
        reverse_angles=reverse_angles,
    )
    disc = [water_cylinder(radius=12.0, half_length=0.5)]
    sino = torch.from_numpy(analytic_projections(src, pix, disc).astype(np.float32))
    vol = katsevich(
        sino,
        traj,
        volume_shape=(25, 9, 9),
        angles=angles,
        detector_spacing=(4.4 * (1085.6 / 595.0), 1.2 * (1085.6 / 595.0)),
        voxel_spacing=(0.4, 1.5, 1.5),
        detector_surface=surface,
        pitch=115.2,
        z_chunk_size=25,
    )
    profile = vol[:, 4, 4].numpy()
    z_coords = (np.arange(25) + 0.5 - 25 / 2.0) * 0.4
    peak_z = float(z_coords[int(np.argmax(profile))])
    # Without +0.5*dz_view alignment (dz_view = 1.2 mm), peak shifts by ~-0.6 mm.
    assert abs(peak_z) <= 0.25, f"axial peak shifted to {peak_z:+.3f} mm (reverse={reverse_angles})"


def test_bicubic_interp_mode_sharpens_high_pitch_ssp_and_autograd():
    """Opt-in interp_mode='bicubic' narrows high-pitch axial SSP, stays differentiable, and rejects invalid modes."""
    traj, angles, src, pix, surface = _make_scan_and_pixels(
        mode="curve",
        sod=595.0,
        sdd=1085.6,
        u_cols=64,
        v_rows=96,
        du_mm=4.4 * (1085.6 / 595.0),
        dv_mm=1.2 * (1085.6 / 595.0),
        n_views=192,
        turns=2.0,
        pitch=115.2,
    )
    disc = [water_cylinder(radius=12.0, half_length=0.5)]
    sino_np = analytic_projections(src, pix, disc).astype(np.float32)

    sino_lin = torch.from_numpy(sino_np)
    sino_cub = torch.from_numpy(sino_np).requires_grad_(True)
    kw = dict(
        volume_shape=(25, 9, 9),
        angles=angles,
        detector_spacing=(4.4 * (1085.6 / 595.0), 1.2 * (1085.6 / 595.0)),
        voxel_spacing=(0.4, 1.5, 1.5),
        detector_surface=surface,
        pitch=115.2,
        z_chunk_size=25,
    )
    vol_lin = katsevich(sino_lin, traj, interp_mode="bilinear", **kw)
    vol_cub = katsevich(sino_cub, traj, interp_mode="bicubic", **kw)
    vol_cub.sum().backward()
    assert sino_cub.grad is not None and torch.isfinite(sino_cub.grad).all()
    assert float(sino_cub.grad.abs().max().item()) > 0.0
    # Bicubic must retain a sharper axial peak on the thin disc than bilinear
    assert float(vol_cub[:, 4, 4].max().item()) > float(vol_lin[:, 4, 4].max().item())
    with pytest.raises(ValueError, match="interp_mode"):
        katsevich(sino_lin, traj, interp_mode="nearest", **kw)
