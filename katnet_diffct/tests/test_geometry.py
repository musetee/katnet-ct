"""Geometry-adapter tests: trajectory/surface -> HelixGeometry."""

import numpy as np
import pytest
import torch

from katnet_diffct import (
    clinical_ffs_offsets,
    cylindrical_surface,
    extract_helix_geometry,
    flat_surface,
    helical_trajectory,
)

SOD, SDD = 570.0, 1040.0
DU_MM, DV_MM = 0.014 * SDD, 12.0          # radians-equivalent col pitch, row mm
U, V = 48, 8


def _helix(n_views=120, turns=2.0, pitch=64.0, a0=0.2, ffs=None):
    angles = a0 + np.arange(n_views) * (2 * np.pi * turns) / n_views
    z = pitch * angles / (2 * np.pi)
    return helical_trajectory(angles, z, sod=SOD, sdd=SDD, ffs_offsets=ffs), angles, z


def test_ideal_helix_roundtrip():
    traj, angles, z = _helix()
    surface = cylindrical_surface(SDD)
    g = extract_helix_geometry(
        traj, (U, V), detector_spacing=(DU_MM, DV_MM),
        detector_surface=surface, pitch=64.0,
    )
    assert g.detector_mode == "curve"
    assert not g.flip_u and not g.flip_v
    assert g.detector_cols == U and g.detector_rows == V
    np.testing.assert_allclose(g.view_angles.numpy(), angles, atol=1e-6)
    assert abs(g.sod - SOD) < 1e-4 and abs(g.sdd - SDD) < 1e-4
    assert abs(g.pitch_per_turn - 64.0) < 1e-9
    assert abs(g.delta_s - (angles[1] - angles[0])) < 1e-8
    # measured column axis = fan angles (i + 0.5 - U/2) * du/sdd
    expect_cols = (np.arange(U) + 0.5 - U / 2) * DU_MM / SDD
    expect_rows = (np.arange(V) + 0.5 - V / 2) * DV_MM
    np.testing.assert_allclose(g.col_coords.numpy(), expect_cols, atol=1e-6)
    np.testing.assert_allclose(g.row_coords.numpy(), expect_rows, atol=1e-6)
    assert abs(g.detector_psize_u - DU_MM / SDD) < 1e-8
    assert abs(g.detector_psize_w - DV_MM) < 1e-6


def test_no_surface_defaults_to_curve():
    traj, _, _ = _helix()
    g = extract_helix_geometry(traj, (U, V),
                               detector_spacing=(DU_MM, DV_MM), pitch=64.0)
    assert g.detector_mode == "curve"
    g2 = extract_helix_geometry(traj, (U, V), detector="flat",
                                detector_spacing=(DU_MM, DV_MM), pitch=64.0)
    assert g2.detector_mode == "flat"


def test_off_center_surface_offsets():
    traj, _, _ = _helix()
    surface = cylindrical_surface(SDD, offset=(2 * DU_MM, -DV_MM))
    g = extract_helix_geometry(traj, (U, V), detector_spacing=(DU_MM, DV_MM),
                               detector_surface=surface, pitch=64.0)
    expect_cols = (np.arange(U) + 0.5 - U / 2) * DU_MM / SDD - 2 * DU_MM / SDD
    expect_rows = (np.arange(V) + 0.5 - V / 2) * DV_MM + DV_MM
    np.testing.assert_allclose(g.col_coords.numpy(), expect_cols, atol=1e-6)
    np.testing.assert_allclose(g.row_coords.numpy(), expect_rows, atol=1e-6)


def test_clinical_style_frames():
    """A clinical_geometry-style trajectory: det_u runs
    against the orbit tangent and the surface returns
    ``(sdd sin γ, -(v - off_v), sdd(cos γ - 1))``. The measured fan angles
    then increase with u (no u-flip) while the stored v axis runs negative
    (v-flip)."""
    traj, angles, z = _helix()
    src, det_c, det_u, det_v = traj
    traj2 = (src, det_c, -det_u, det_v)
    # exact clinical.py surface: frame normal points source->detector, which
    # is bend=-1 in our convention
    surface = cylindrical_surface(SDD, bend=-1.0)
    surface_v_flip = lambda u, v: torch.stack(  # noqa: E731
        (surface(u, v)[..., 0], -surface(u, v)[..., 1], surface(u, v)[..., 2]),
        dim=-1)
    g = extract_helix_geometry(traj2, (U, V), detector_spacing=(DU_MM, DV_MM),
                               detector_surface=surface_v_flip, pitch=64.0)
    assert g.detector_mode == "curve"
    assert not g.flip_u and g.flip_v
    expect_cols = (np.arange(U) + 0.5 - U / 2) * DU_MM / SDD
    expect_rows = (np.arange(V) + 0.5 - V / 2) * DV_MM
    np.testing.assert_allclose(g.col_coords.numpy(), expect_cols, atol=1e-6)
    np.testing.assert_allclose(g.row_coords.numpy(), expect_rows, atol=1e-6)


def test_reversed_surface_flags_u_flip():
    """A surface whose tangent offsets run against the stored index makes the
    measured fan angle decrease with u; the extractor must flag a u-flip."""
    traj, _, _ = _helix()
    inner = cylindrical_surface(SDD)

    def reversed_surface(u, v):
        o = inner(u, v)
        return torch.stack((-o[..., 0], o[..., 1], o[..., 2]), dim=-1)

    g = extract_helix_geometry(traj, (U, V), detector_spacing=(DU_MM, DV_MM),
                               detector_surface=reversed_surface, pitch=64.0)
    assert g.detector_mode == "curve"
    assert g.flip_u and not g.flip_v
    np.testing.assert_allclose(
        g.col_coords.numpy(), (np.arange(U) + 0.5 - U / 2) * DU_MM / SDD,
        atol=1e-6)


def test_flat_surface_detection():
    traj, _, _ = _helix()
    g = extract_helix_geometry(traj, (U, V), detector="auto",
                               detector_spacing=(DU_MM, DV_MM),
                               detector_surface=flat_surface(), pitch=64.0)
    assert g.detector_mode == "flat"
    # flat-mode column coordinate is the lateral mm coordinate
    np.testing.assert_allclose(
        g.col_coords.numpy(), (np.arange(U) + 0.5 - U / 2) * DU_MM, atol=1e-4)


def test_ffs_trajectory_extracts_with_nominal_angles():
    n = 60
    rng = np.random.default_rng(0)
    ffs = np.stack([
        rng.uniform(-1e-3, 1e-3, n),          # dphi ~ 1 mrad
        rng.uniform(-0.5, 0.5, n),            # dz <= 0.5 mm
        rng.uniform(-0.8, 0.8, n),            # drho <= 0.8 mm
    ], axis=1)
    traj, angles, z = _helix(n_views=n, ffs=ffs)
    surface = cylindrical_surface(SDD)
    with pytest.warns(UserWarning, match="per-view detector coordinates"):
        g = extract_helix_geometry(traj, (U, V), detector="curve",
                                   detector_spacing=(DU_MM, DV_MM),
                                   detector_surface=surface, angles=angles,
                                   pitch=64.0)
    assert abs(g.sdd - SDD) < 3.0


def test_clinical_ffs_offsets_sign():
    class Scan:
        focal_angle_offset = np.array([0.001, -0.002])
        focal_z_offset = np.array([0.4, -0.4])
        focal_radius_offset = np.array([0.7, 0.7])

    o = clinical_ffs_offsets(Scan())
    np.testing.assert_allclose(
        o.numpy(), [[0.001, -0.4, 0.7], [-0.002, 0.4, 0.7]])


def test_rejects_nonuniform_views():
    angles = np.sort(np.random.default_rng(1).uniform(0, 4 * np.pi, 40))
    z = 64.0 * angles / (2 * np.pi)
    traj = helical_trajectory(angles, z, sod=SOD, sdd=SDD)
    with pytest.raises(ValueError, match="uniformly sampled"):
        extract_helix_geometry(traj, (U, V), detector_spacing=(DU_MM, DV_MM))


def test_extract_helix_geometry_accepts_grad_and_device_tensors():
    """BUG-13 regression: trajectory and angles may carry requires_grad or live on CUDA."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    traj, angles, _ = _helix()
    traj_t = tuple(t.to(device=device).requires_grad_(True) for t in traj)
    angles_t = torch.as_tensor(angles, dtype=torch.float32, device=device).requires_grad_(True)
    g1 = extract_helix_geometry(
        traj_t, (U, V), detector_spacing=(DU_MM, DV_MM),
        detector_surface=cylindrical_surface(SDD), angles=angles_t, pitch=64.0,
    )
    g2 = extract_helix_geometry(
        traj_t, (U, V), detector_spacing=(DU_MM, DV_MM),
        detector_surface=cylindrical_surface(SDD), pitch=64.0,
    )
    assert g1.detector_mode == "curve" and g2.detector_mode == "curve"
    assert abs(g1.z_offset) < 1e-3 and abs(g2.z_offset) < 1e-3
