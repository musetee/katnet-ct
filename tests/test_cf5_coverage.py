"""Regression checks for the last axial interpolation cell at each PI endpoint."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from KatNet.core.plan import KatsevichPlan
from examples.differentiability import synthetic_helix as helix


def _plan(mode="curve", pitch=24.0, **kwargs):
    f = helix.Fixture()
    du = f.du_rad if mode == "curve" else f.du_mm
    return KatsevichPlan.from_geometry(
        detector_mode=mode, sod=f.sod, sdd=f.sdd, pitch_per_turn=pitch,
        col_coords=(np.arange(f.n_cols) + 0.5 - f.n_cols / 2) * du,
        row_coords=(np.arange(f.n_rows) + 0.5 - f.n_rows / 2) * f.dv_mm,
        detector_psize_u=du, detector_psize_w=f.dv_mm,
        dtype=torch.float64, **kwargs,
    )


@pytest.mark.parametrize("mode", ["curve", "flat"])
@pytest.mark.parametrize("pitch", [24., -24.])
def test_cf5_brackets_pi_endpoints_without_spreading_zeros(mode, pitch):
    plan = _plan(mode, pitch)
    # The PI endpoints at the central ray are ±6 mm at isocentre.
    # Their bilinear footprints include ±6.75 mm as well as ±5.25 mm.
    assert plan.wk_index_map_cf3.min() >= 0
    assert plan.wk_index_map_cf3.max() <= plan.detector_rows - 1
    w = plan.wk_index_map_cf5
    cf5 = plan.cf5_table.apply(w[None])[0]
    rows = torch.arange(3, 13, dtype=w.dtype)
    torch.testing.assert_close(cf5[3:13], rows[:, None].expand(-1, w.shape[1]))
    assert (cf5[[0, -1]] == 0).all()


def test_explicit_psi_list_keeps_its_original_samples():
    psi = np.linspace(-1.3, 1.3, 17)
    plan = _plan(psi_list=psi)
    np.testing.assert_array_equal(plan.psi_list, psi)


def test_gaussian_phantom_lower_left_profile():
    # Use the same adjacent planes and physical coordinates as the public viewer.
    f = replace(helix.Fixture(), vol=(2, 61, 61), spacing=(0.5,) * 3)
    rec = helix.recon(f, helix.analytic_sinogram(f), iso_z=7.25, window="none").numpy()
    z, y, x = np.mgrid[7:7.6:0.5, -15:15.5:0.5, -15:15.5:0.5]
    truth = sum(
        a * np.exp(-0.5 * sum(((v - c[i]) / s[i]) ** 2 for i, v in enumerate((x, y, z))))
        for c, s, a in f.blobs
    )
    corner = (x <= -10) & (y <= -3)
    assert truth[corner].min() > 0
    assert rec[corner].min() > 0
    assert rec.min() < -0.08  # the negative Gaussian remains visible
    assert np.abs(rec - truth).mean() < 0.001


def test_lower_pitch_needs_multiple_curves_per_end():
    plan = _plan(pitch=12.0)
    # A shorter travel per turn reduces the axial increment per curve.
    # The first extra curve reaches only 3.5 mm. The neighbour is at 3.75 mm.
    assert plan.cf5_table.valid_mask[:, 5:11].all()
    assert plan.psi_list.numel() == 21
    nominal = _plan(pitch=12.0, psi_samples=17)
    assert torch.equal(plan.psi_list[2:-2], nominal.psi_list)


@pytest.mark.parametrize("mode", ["curve", "flat"])
def test_no_extra_curve_when_detector_has_no_room(mode):
    # At 42 mm/turn, another complete curve would run off the detector.
    plan = _plan(mode=mode, pitch=42.0)
    original = _plan(mode=mode, pitch=42.0, psi_samples=17)
    torch.testing.assert_close(plan.psi_list, original.psi_list)
    assert torch.equal(plan.cf5_table.valid_mask, original.cf5_table.valid_mask)
