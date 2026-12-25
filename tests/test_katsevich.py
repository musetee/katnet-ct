"""katsevich() acceptance tests: analytic phantom, KatNet parity, autograd."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from KatNet import cylindrical_surface, helical_trajectory, katsevich

try:
    from tests.phantom import (
        WATER_MU,
        analytic_projections,
        ground_truth,
        sphere,
        water_cylinder,
    )
except ModuleNotFoundError:
    from phantom import (
        WATER_MU,
        analytic_projections,
        ground_truth,
        sphere,
        water_cylinder,
    )

SOD, SDD = 570.0, 1040.0
DU_MM, DV_MM = 0.014 * SDD, 12.0
U, V = 48, 8
N_VIEWS = 240
TURNS = 2.0
PITCH = 64.0

# volume: (D, H, W) and (dz, dy, dx) — kept tiny for CPU fp32
VOL = (16, 32, 32)
SPACING = (1.5, 1.5, 1.5)
Z0 = 0.0


def _scan():
    """Ideal two-turn helix centred so its z range brackets the volume."""
    a0 = -np.pi * TURNS
    angles = a0 + np.arange(N_VIEWS) * (2 * np.pi * TURNS) / N_VIEWS
    z = PITCH * angles / (2 * np.pi) + Z0
    traj = helical_trajectory(angles, z, sod=SOD, sdd=SDD)
    return traj, angles, z


def _shapes():
    return [
        water_cylinder(radius=14.0, half_length=14.0),
        sphere(4.0, 2.0, 1.5, 3.0, 200.0),
        sphere(-5.0, -4.0, -2.0, 2.0, -120.0),
    ]


def _sinogram(traj):
    """Exact line integrals on the physical cylindrical detector, computed
    from first principles — pixels at src + sdd(sin g . u + cos g . in) + w v."""
    src = traj[0].numpy().astype(np.float64)
    a = np.arctan2(src[:, 1], src[:, 0])
    a = np.unwrap(a)
    tangent = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], axis=1)
    inward = np.stack([-np.cos(a), -np.sin(a), np.zeros_like(a)], axis=1)
    vhat = np.stack([np.zeros_like(a), np.zeros_like(a), np.ones_like(a)], axis=1)

    gamma = (np.arange(U) + 0.5 - U / 2) * DU_MM / SDD          # fan angles
    w = (np.arange(V) + 0.5 - V / 2) * DV_MM                  # row heights
    G, W = np.meshgrid(gamma, w, indexing="ij")               # (U, V)

    pix = (src[:, None, None, :]
           + SDD * np.sin(G)[None, :, :, None] * tangent[:, None, None, :]
           + SDD * np.cos(G)[None, :, :, None] * inward[:, None, None, :]
           + W[None, :, :, None] * vhat[:, None, None, :])    # (views, U, V, 3)
    sino_uv = analytic_projections(src, pix, _shapes())       # (views, U, V)
    return torch.from_numpy(sino_uv.astype(np.float32))


def _katnet_geometry():
    """The geometry namespace KatNet's pipeline expects, built from the same
    parameters — mirroring KatNet.dataset.geometry's conventions."""
    _, angles, _ = _scan()
    delta_s = float(angles[1] - angles[0])
    col_coords = ((np.arange(U) + 0.5 - U / 2) * DU_MM / SDD).astype(np.float32)
    row_coords = ((np.arange(V) + 0.5 - V / 2) * DV_MM).astype(np.float32)
    D, H, W = VOL
    dz, dy, dx = SPACING
    z_coord = ((np.arange(D) + 0.5 - D / 2) * dz + Z0).astype(np.float32)
    y_coord = ((np.arange(H) + 0.5 - H / 2) * dy).astype(np.float32)
    x_coord = ((np.arange(W) + 0.5 - W / 2) * dx).astype(np.float32)
    alpha_m = (DU_MM / SDD) * U / 2
    M = int(0.5 * V * (1 + (np.pi / 2 + alpha_m) * np.tan(alpha_m)))
    psi_list = (np.linspace(-np.pi / 2 - alpha_m, np.pi / 2 + alpha_m, 2 * M + 1)
                * (1 if PITCH >= 0 else -1)).astype(np.float32)
    return SimpleNamespace(
        detector_mode="curve",
        detector_cols=U, detector_rows=V,
        detector_rows_center=V / 2.0,
        detector_psize_u=np.float32(DU_MM / SDD),
        detector_psize_w=np.float32(DV_MM),
        col_coords=col_coords, row_coords=row_coords,
        cf1_col_coords=col_coords + 0.5 * np.float32(DU_MM / SDD),
        cf1_row_coords=row_coords,
        psi_list=psi_list,
        sod=np.float32(SOD), sdd=np.float32(SDD),
        pitch_per_turn_orig=np.float32(PITCH),
        total_projs=N_VIEWS,
        delta_s=np.float32(delta_s),
        lambda_0=np.float32(angles[0]),
        source_pos=(np.arange(N_VIEWS) * delta_s).astype(np.float32),
        gantry_begin_z=np.float32(angles[0] * PITCH / (2 * np.pi)),
        gantry_movements=(np.arange(N_VIEWS) * delta_s * PITCH / (2 * np.pi)
                          ).astype(np.float32),
        x_coord=x_coord, y_coord=y_coord, z_coord=z_coord,
        hu_factor=np.float32(WATER_MU),
        td_smoothing=np.float32(0.6),
        flip_x_direction=False,
    )


def _katsevich_new(sino_uv, angles=None):
    traj, _, _ = _scan()
    return katsevich(
        sino_uv, traj, VOL,
        angles=angles,
        detector_spacing=(DU_MM, DV_MM),
        voxel_spacing=SPACING,
        isocenter=(0.0, 0.0, Z0),
        detector_surface=cylindrical_surface(SDD),
        pitch=PITCH,
        window="shepp-logan",
        z_chunk_size=4,
        dtype=torch.float32,
    )


def _katsevich_reference(sino_uv):
    from KatNet import katsevich_reconstruct_pipeline
    out = katsevich_reconstruct_pipeline(
        sino_uv.transpose(1, 2).contiguous(),   # (views, rows, cols)
        _katnet_geometry(),
        device="cpu",
        dtype=torch.float32,
        hu_calibration=False,
        filter_name="shepp-logan",
        z_chunk_size=4,
        stream_filtering=True,
        lambda_range_method="pi_line",
    )
    return out


def test_analytic_phantom_rmse():
    sino = _sinogram(_scan()[0])
    recon = _katsevich_new(sino)
    truth = torch.from_numpy(ground_truth(VOL, SPACING, (0, 0, Z0), _shapes())
                             .astype(np.float32))
    rmse = float(torch.sqrt(((recon - truth) ** 2).mean()))
    rel = rmse / WATER_MU
    print(f"\nphantom RMSE: {rmse:.5f} ({rel:.2%} of water)")
    assert rel < 0.45


def test_parity_vs_katnet():
    pytest.importorskip("KatNet.katnet_main")
    sino = _sinogram(_scan()[0])
    _, angles, _ = _scan()
    # Both KatNet.katsevich and KatNet.katsevich_reconstruct_pipeline
    # return canonical (D, H, W) = (z, y, x) with no transpose.
    new = _katsevich_new(sino, angles=angles)
    ref = _katsevich_reference(sino)
    diff = (new - ref).abs()
    scale = ref.abs().max()
    print(f"\nparity: max|diff|={diff.max():.3e} rel={diff.max()/scale:.3e}")
    assert float(diff.max()) < 1e-4 * float(scale) + 1e-6


def test_autograd_finite_difference():
    torch.manual_seed(0)
    sino = _sinogram(_scan()[0])
    sino = sino.requires_grad_(True)
    traj, _, _ = _scan()
    vol = katsevich(sino, traj, (6, 16, 16),
                    detector_spacing=(DU_MM, DV_MM),
                    voxel_spacing=(1.5, 1.5, 1.5),
                    isocenter=(0.0, 0.0, Z0),
                    detector_surface=cylindrical_surface(SDD),
                    pitch=PITCH, window="shepp-logan",
                    dtype=torch.float32)
    probe = vol[2, 7, 8] + vol[3, 9, 5]       # scalar probe
    grad = torch.autograd.grad(probe, sino)[0]
    assert torch.isfinite(grad).all()
    assert float(grad.abs().max()) > 0.0

    # finite-difference spot check on the elements with the largest grads
    flat_idx = grad.abs().flatten().argsort(descending=True)[:3]
    idx = [np.unravel_index(int(t), grad.shape) for t in flat_idx]
    eps = 1e-3
    sino_np = sino.detach()
    for k, i, j in idx:
        def probe_at(s):
            v = katsevich(s, traj, (6, 16, 16),
                          detector_spacing=(DU_MM, DV_MM),
                          voxel_spacing=(1.5, 1.5, 1.5),
                          isocenter=(0.0, 0.0, Z0),
                          detector_surface=cylindrical_surface(SDD),
                          pitch=PITCH, window="shepp-logan",
                          dtype=torch.float32)
            return float(v[2, 7, 8] + v[3, 9, 5])
        sp = sino_np.clone(); sp[k, i, j] += eps
        sm = sino_np.clone(); sm[k, i, j] -= eps
        fd = (probe_at(sp) - probe_at(sm)) / (2 * eps)
        auto = float(grad[k, i, j])
        print(f"\ngrad[{k},{i},{j}]: autograd={auto:.5e} fd={fd:.5e}")
        assert abs(fd - auto) < 0.15 * max(abs(auto), abs(fd), 1e-9) + 1e-6


def test_window_and_td_window_smoke():
    sino = _sinogram(_scan()[0])
    traj, _, _ = _scan()
    for kwargs in ({"window": "ram-lak"}, {"lambda_range": "td_window"}):
        v = katsevich(sino, traj, (4, 8, 8),
                      detector_spacing=(DU_MM, DV_MM),
                      voxel_spacing=(1.5, 1.5, 1.5),
                      isocenter=(0.0, 0.0, Z0),
                      detector_surface=cylindrical_surface(SDD),
                      pitch=PITCH, dtype=torch.float32, **kwargs)
        assert v.shape == (4, 8, 8) and torch.isfinite(v).all()


def test_water_attenuation_hu():
    sino = _sinogram(_scan()[0])
    traj, _, _ = _scan()
    raw = katsevich(sino, traj, (4, 8, 8),
                    detector_spacing=(DU_MM, DV_MM),
                    voxel_spacing=1.5, isocenter=(0, 0, Z0),
                    detector_surface=cylindrical_surface(SDD),
                    pitch=PITCH, dtype=torch.float32)
    hu = katsevich(sino, traj, (4, 8, 8),
                   detector_spacing=(DU_MM, DV_MM),
                   voxel_spacing=1.5, isocenter=(0, 0, Z0),
                   detector_surface=cylindrical_surface(SDD),
                   pitch=PITCH, water_attenuation=WATER_MU,
                   dtype=torch.float32)
    torch.testing.assert_close(hu, 1000 * (raw - WATER_MU) / WATER_MU)
