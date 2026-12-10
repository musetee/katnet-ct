"""Tests for the bone beam-hardening correction (KatNet/correction/beam_hardening.py)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from KatNet.correction.beam_hardening import (
    build_physics_model,
    correct_bone_beam_hardening,
    nist_mu_mm_inv,
    pass1_geometry,
    segment_water_displacement_bone_fraction,
)


@pytest.fixture(scope="module")
def physics():
    return build_physics_model()


def test_nist_water_at_70_kev():
    # NIST XCOM water at 70 keV: mu/rho ~ 0.1929 cm^2/g -> 0.01929 1/mm
    assert float(nist_mu_mm_inv("water", 70.0)) == pytest.approx(0.0193, rel=0.01)
    with pytest.raises(ValueError):
        nist_mu_mm_inv("lead", 70.0)


def test_physics_model(physics):
    assert physics.photon_weights.sum() == pytest.approx(1.0)
    assert physics.water_wpc_max_err_hu < 0.01
    assert 50.0 < physics.e_mean_kev < 80.0
    # water-only rays need no correction; bone adds a positive error that grows with bone path
    assert np.allclose(physics.bhc_delta_p_lut[:, 0], 0.0, atol=1e-6)
    lb = np.array([0.0, 10.0, 30.0])
    dp = physics.lookup_bhc_delta_p(np.full(3, 200.0), lb)
    assert dp[0] == pytest.approx(0.0, abs=1e-6) and 0.0 < dp[1] < dp[2]


def _poly_water_precorrected(physics, lw, lb):
    return physics.forward_polychromatic(lw, lb, apply_water_precorrection=True).astype(np.float32)


def test_correction_with_true_bone_path_gives_monochromatic_data(physics):
    rng = np.random.default_rng(0)
    lw = rng.uniform(50.0, 300.0, (40, 4, 16))
    lb = rng.uniform(0.0, 40.0, lw.shape)
    g_poly = _poly_water_precorrected(physics, lw, lb)
    g_mono = physics.mu_water_70 * lw + physics.mu_bone_70 * lb
    corrected, dp_max = correct_bone_beam_hardening(g_poly, lb.astype(np.float32), physics, view_chunk=7)
    assert np.abs(g_poly - g_mono).max() > 0.05          # the error being corrected is real
    # water path is estimated from the uncorrected value and the table is interpolated: residual ~0.1 %
    np.testing.assert_allclose(corrected, g_mono, rtol=1e-3, atol=1e-3)
    assert np.abs(corrected - g_mono).max() < 0.05 * np.abs(g_poly - g_mono).max()
    assert dp_max > 0.05
    # data on another attenuation scale: the correction is applied in 70 keV units and scaled back
    s = 0.9
    scaled, _ = correct_bone_beam_hardening(g_poly / s, lb.astype(np.float32), physics, line_integral_scale=s)
    np.testing.assert_allclose(scaled * s, corrected, rtol=1e-5, atol=1e-5)


def test_bone_segmentation(physics):
    hu = np.array([0.0, 100.0, 300.0, 1000.0, 1900.0])
    f = segment_water_displacement_bone_fraction(physics.hu_to_mu(hu), physics)
    assert f[0] == 0.0 and f[1] < 0.01
    assert np.all(np.diff(f) > 0)


def test_pass1_geometry_covers_the_scan():
    geometry = SimpleNamespace(col_coords=np.linspace(-0.4, 0.4, 801), detector_psize_u=0.001, sod=595.0,
                               z_coord=np.linspace(500.0, 41.0, 154), x_coord=np.zeros(512), y_coord=np.zeros(512))
    g1, center = pass1_geometry(geometry, voxel_mm=1.5, z_margin_mm=30.0)
    radius = 595.0 * math.sin(0.4005)
    assert g1.x_coord[-1] >= radius - 1.5 and np.allclose(np.diff(g1.x_coord), 1.5)
    assert g1.z_coord[0] == pytest.approx(11.0) and g1.z_coord[-1] >= 530.0
    assert np.all(np.diff(g1.z_coord) > 0)
    assert center == (0.0, 0.0, pytest.approx(0.5 * (g1.z_coord[0] + g1.z_coord[-1])))
    assert geometry.x_coord.size == 512  # the input geometry is untouched
