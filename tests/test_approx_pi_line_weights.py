"""Tests for ``ApproximatePiLineWeights`` (Noo, Pack & Heuscher 2003, eqs. (59)--(64)).

The class replaces the exact pi-line solve of ``PiLineIndexTheta`` by
trapezoidal integration weights read off the Tam--Danielsson window
residuals.  The first batch patches the residuals with linear ramps so the
crossing positions and the expected weights are known exactly; the second
checks the interval against the Newton pi-line solve on a real helix; the
last runs the full pipeline end to end.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from KatNet.baseline.recon_kat import reconstruct_volume
from KatNet.layers.backprojection import (
    ApproximatePiLineWeights,
    KatsevichBackprojectionGPU,
    find_lambda_range_by_approximate_pi_line,
    find_lambda_range_by_pi_line,
)

from test_ffs_helix import centroid, scan, sphere_projection

SOD, SDD, PITCH = 595.0, 1085.6, 34.43


def _weights_obj(theta, grid=(2, 2, 2)):
    """Weights object on a small voxel grid; residuals are patched per test."""
    x = torch.linspace(-50.0, 50.0, grid[0])
    y = torch.linspace(-50.0, 50.0, grid[1])
    z = torch.linspace(-5.0, 5.0, grid[2])
    return ApproximatePiLineWeights(
        theta=torch.as_tensor(theta, dtype=torch.float32),
        z_source=torch.zeros(len(theta)),
        x=x, y=y, z=z,
        R0=SOD, D=SDD, pitch_per_turn=PITCH, lambda_0=0.0,
    )


def _linear_residuals(w, lam_i, lam_o):
    """r_in < 0 before ``lam_i``, r_out < 0 after ``lam_o``; both linear in lambda."""

    def fake(lam):
        lam_v = lam.view(-1, 1, 1, 1)
        shape = (lam_v.shape[0], *w.x.shape)
        return (lam_v - lam_i).expand(shape), (lam_o - lam_v).expand(shape)

    w._residuals = fake


def test_boundary_weights_match_equation_64():
    step = 0.1
    lam_i, lam_o = 3.35, 7.62  # not on the sampling grid
    w = _weights_obj(step * torch.arange(100))
    _linear_residuals(w, lam_i, lam_o)

    weights = w[:]
    assert weights.shape == (100, 2, 2, 2)
    wk = weights[:, 0, 0, 0]

    # Sample just before the interval: (1 + d_in)^2 / 2, d_in = -0.5.
    assert wk[33].item() == pytest.approx(0.125, abs=1e-4)
    # First sample inside: 1/2 + d_in - d_in^2/2, d_in = 0.5.
    assert wk[34].item() == pytest.approx(0.875, abs=1e-4)
    # Interior.
    assert torch.equal(wk[35:76], torch.ones(41))
    # Last sample inside: 1/2 + d_out - d_out^2/2, d_out = 0.2.
    assert wk[76].item() == pytest.approx(0.68, abs=1e-4)
    # Sample just after the interval: (1 + d_out)^2 / 2, d_out = -0.8.
    assert wk[77].item() == pytest.approx(0.02, abs=1e-4)
    # Everything else is zero.
    assert wk[:33].sum().item() == 0.0 and wk[78:].sum().item() == 0.0
    # The trapezoid sum is the interval length for these exact crossings.
    assert (wk.sum() * step).item() == pytest.approx(lam_o - lam_i, abs=5e-4)


def test_weights_are_order_independent():
    """The same lambda value gives the same weight in reversed storage order."""
    step = 0.1
    lam_i, lam_o = 3.35, 7.62
    theta = step * torch.arange(100)
    asc = _weights_obj(theta)
    desc = _weights_obj(torch.flip(theta, dims=[0]))
    _linear_residuals(asc, lam_i, lam_o)
    _linear_residuals(desc, lam_i, lam_o)

    assert torch.allclose(asc[:], torch.flip(desc[:], dims=[0]), rtol=1e-4, atol=1e-5)


def test_interval_outside_scan_gives_zero():
    w = _weights_obj(0.1 * torch.arange(100))
    _linear_residuals(w, 20.0, 25.0)  # crossing beyond the last view
    assert w[:].sum().item() == 0.0


def test_interval_covering_scan_gives_ones():
    w = _weights_obj(0.1 * torch.arange(100))
    _linear_residuals(w, -1.0, 20.0)  # every view inside
    assert torch.equal(w[:], torch.ones(100, 2, 2, 2))


def test_interval_length_matches_exact_pi_line():
    """On a real helix the trapezoid sum must reproduce the pi-line interval length."""
    g = scan(views=2304, rows=32, cols=368, dv=2.1894, du=2.5716,
             col_center=184.8125, grid_center=(100.0, -60.0, 10.0), grid=(4, 4, 4))
    x = torch.as_tensor(g.x_coord)
    y = torch.as_tensor(g.y_coord)
    z = torch.as_tensor(g.z_coord)
    delta_s = float(g.delta_s)

    _, _, exact = find_lambda_range_by_pi_line(
        x=x, y=y, z=z,
        h=float(g.pitch_per_turn_orig) / (2 * math.pi * float(g.sod)),
        R=float(g.sod), delta_s=delta_s, lambda_0=float(g.lambda_0),
        theta_all=torch.as_tensor(g.source_pos) + float(g.lambda_0),
        total_projs=int(g.total_projs), margin=1)
    # Both objects present the (Ny, Nx, Nz) layout that backproject_chunk
    # consumes (voxel grid built from meshgrid(x, y, "xy")).
    exact_len = exact.s_t_p - exact.s_b_p  # absolute-angle interval length

    # Same shifted filtered-projection grid as the approx_pi_line branch uses.
    theta_filtered = torch.as_tensor(g.source_pos) + 0.5 * delta_s
    z_filtered = torch.as_tensor(g.gantry_begin_z + g.gantry_movements) + (
        float(g.pitch_per_turn_orig) / (2 * math.pi)
    ) * (0.5 * delta_s)
    _, _, approx = find_lambda_range_by_approximate_pi_line(
        x=x, y=y, z=z, delta_s=delta_s, lambda_0=float(g.lambda_0),
        theta_all=theta_filtered, z_pos_source=z_filtered,
        total_projs=int(g.total_projs), R0=float(g.sod), D=float(g.sdd),
        pitch_per_turn=float(g.pitch_per_turn_orig))
    approx_len = approx[:].sum(dim=0) * abs(delta_s)

    assert approx_len.shape == exact_len.shape
    assert torch.allclose(approx_len, exact_len, atol=2.0 * abs(delta_s))


def test_backprojection_module_validates_method():
    KatsevichBackprojectionGPU(lambda_range_method="approx_pi_line")
    with pytest.raises(ValueError):
        KatsevichBackprojectionGPU(lambda_range_method="bogus")


def test_approx_pi_line_reconstructs_sphere(tmp_path, monkeypatch):
    """End-to-end smoke: a sphere reconstructed with approx_pi_line lands on target."""
    monkeypatch.chdir(tmp_path)
    g = scan(views=2304, rows=32, cols=368, dv=2.1894, du=2.5716,
             col_center=184.8125, grid_center=(100.0, -60.0, 10.0), grid=(24, 24, 16))
    truth = np.array([100.0, -60.0, g.z_mid + 10.0])
    sinogram = sphere_projection(g, None, truth, 6.0)
    args = SimpleNamespace(
        ffs="nominal", filter_name="none", cf5_col_chunk=128,
        backproject_lambda_chunk_size=16, lambda_range_method="approx_pi_line",
        z_chunk_size=4, cf_batch_size=128, save_rebin_map=False)
    volume = reconstruct_volume(
        sinogram, (len(g.z_coord), len(g.y_coord), len(g.x_coord)), g, args,
        torch.device("cpu"))
    assert torch.isfinite(volume).all()
    assert float(volume.max()) > 0.8 * 0.0192
    error = centroid(volume, g) - truth
    assert np.abs(error).max() <= 0.19
