"""CPU gradient checks on synthetic helical projections."""
from pathlib import Path
import sys
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "katnet_diffct" / "src"))
from examples.differentiability import synthetic_helix as vd

@pytest.fixture(scope="module")
def setup():
    fx = vd.SMOKE
    return fx, vd.analytic_sinogram(fx), vd.test_images(fx)

DZ0 = 0.17705098312484235  # mm, away from interpolation boundaries

def test_z_offset_stays_float_without_grad():
    from katnet_diffct.geometry import extract_helix_geometry
    fx = vd.SMOKE
    plain = extract_helix_geometry(vd.build_trajectory(fx, 0.3), (fx.n_cols, fx.n_rows),
                                   detector_spacing=(fx.du_mm, fx.dv_mm), pitch=fx.pitch)
    assert isinstance(plain.z_offset, float)
    dz = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    live = extract_helix_geometry(vd.build_trajectory(fx, dz), (fx.n_cols, fx.n_rows),
                                  detector_spacing=(fx.du_mm, fx.dv_mm), pitch=fx.pitch)
    assert isinstance(live.z_offset, torch.Tensor) and live.z_offset.requires_grad
    assert float(live.z_offset.detach()) == pytest.approx(plain.z_offset, abs=1e-12)
    (g,) = torch.autograd.grad(live.z_offset, dz)
    assert float(g) == pytest.approx(1.0, abs=1e-12)


def test_deltaz_gradient_matches_rebuilt_forward_fd(setup):
    fx, sino, us = setup
    u = us["gauss0"]
    p = torch.tensor(DZ0, dtype=torch.float64, requires_grad=True)
    (g,) = torch.autograd.grad((vd.recon(fx, sino, delta_z=p) * u).sum(), p)
    assert float(g) != 0.0
    h = 1e-4
    with torch.no_grad():
        fd = float(((vd.recon(fx, sino, delta_z=DZ0 + h) - vd.recon(fx, sino, delta_z=DZ0 - h))
                    * u).sum()) / (2 * h)
    assert abs(float(g) - fd) <= 1e-6 * abs(fd) + 1e-10


def test_deltaz_equals_minus_isocenter_z_gradient(setup):
    fx, sino, us = setup
    u = us["zramp"]
    p = torch.tensor(DZ0, dtype=torch.float64, requires_grad=True)
    (gd,) = torch.autograd.grad((vd.recon(fx, sino, delta_z=p) * u).sum(), p)
    q = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    (gz,) = torch.autograd.grad((vd.recon(fx, sino, delta_z=DZ0, iso_z=q) * u).sum(), q)
    assert abs(float(gd) + float(gz)) <= 1e-10 * abs(float(gz))


def test_adjoint_dot_product(setup):
    fx, sino, _ = setup
    g = torch.Generator().manual_seed(7)
    p = torch.randn(sino.shape, generator=g, dtype=torch.float64)
    u = torch.randn(fx.vol, generator=g, dtype=torch.float64)
    with torch.no_grad():
        a = float((vd.recon(fx, p, delta_z=DZ0) * u).sum())
    pl = torch.zeros_like(p, requires_grad=True)
    (rtu,) = torch.autograd.grad(vd.recon(fx, pl, delta_z=DZ0), pl, grad_outputs=u)
    b = float((p * rtu).sum())
    assert abs(a - b) <= 1e-10 * max(abs(a), abs(b))


def test_other_scanner_geometry_stays_disconnected(setup):
    fx, sino, us = setup
    u = us["gauss0"]
    pitch = torch.tensor(fx.pitch, dtype=torch.float64, requires_grad=True)
    dv = torch.tensor(fx.dv_mm, dtype=torch.float64, requires_grad=True)
    vz = torch.tensor(fx.spacing[0], dtype=torch.float64, requires_grad=True)
    ang = torch.tensor(vd.view_angles(fx), dtype=torch.float64, requires_grad=True)
    pl = sino.clone().requires_grad_(True)
    J = (vd.recon(fx, pl, delta_z=DZ0, pitch=pitch, angles=ang,
                  detector_spacing=(fx.du_mm, dv),
                  voxel_spacing=(vz, fx.spacing[1], fx.spacing[2])) * u).sum()
    grads = torch.autograd.grad(J, [pitch, dv, vz, ang], allow_unused=True)
    assert all(gr is None for gr in grads)


@pytest.mark.parametrize("index", range(32))
def test_knot_gradient_matches_fd(setup, index):
    from KatNet.train.learnable_hilbert_window import LearnableHilbertWindow
    fx, sino, us = setup
    win = LearnableHilbertWindow(n_freq_knots=32, initial_filter_name="none").double()
    u = us["gauss1"]
    (g,) = torch.autograd.grad((vd.recon(fx, sino, delta_z=DZ0, window=win) * u).sum(),
                               win.raw_freq_knots)
    d = torch.zeros(32, dtype=torch.float64)
    d[index] = 1.0
    h = 1e-4
    vals = []
    with torch.no_grad():
        for s in (+h, -h):
            win.raw_freq_knots.copy_(s * d)
            vals.append(float((vd.recon(fx, sino, delta_z=DZ0, window=win) * u).sum()))
        win.raw_freq_knots.zero_()
    fd = (vals[0] - vals[1]) / (2 * h)
    assert abs(float(g[index]) - fd) <= 1e-6 * abs(fd) + 1e-10


def test_grid_gradient_matches_fd(setup):
    fx, sino, us = setup
    u = us["zramp"]
    def objective(z):
        return (vd.recon(fx, sino, delta_z=DZ0, iso_z=z) * u).sum()

    z = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    (grad,) = torch.autograd.grad(objective(z), z)
    h = 1e-4
    fd = (objective(h) - objective(-h)) / (2 * h)
    assert float(grad) == pytest.approx(float(fd), rel=1e-6, abs=1e-10)
