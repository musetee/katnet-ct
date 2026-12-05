from types import SimpleNamespace

import numpy as np
import pytest
import torch

from KatNet.baseline.recon_sirt import build_projector, resample_to_slices, solver_grid
from KatNet.dataset.focal_spot import shifted_source


def geometry():
    return SimpleNamespace(
        sod=570., sdd=1040., detector_rows=8, detector_cols=48,
        col_coords=(np.arange(48) - 23.5) * .014,
        row_coords=(np.arange(8) - 3.5) * 12.,
        source_pos=np.linspace(0, 4 * np.pi, 48, endpoint=False), lambda_0=.2,
        gantry_movements=np.linspace(-140, 140, 48), gantry_begin_z=0.,
        detector_mode="curve", ffs_reverse_views=True,
        phantom_voxel_size_xy=25., phantom_voxel_size_z=25.,
        x_coord=(np.arange(6) - 2.5) * 25., y_coord=(np.arange(6) - 2.5) * 25.,
        z_coord=(np.arange(6) - 2.5) * 25.)


@pytest.fixture
def diffct():
    module = pytest.importorskip("diffct")
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield module
    torch.set_num_threads(previous)


def projector(g, parser, grid=None, **kwargs):
    if grid is None:
        grid = SimpleNamespace(shape=(16, 16, 16), step=25., center=np.zeros(3))
    return build_projector(g, parser, grid.shape, grid.step, grid.center,
                           torch.device("cpu"), backend="torch", **kwargs)


def test_no_ffs_is_identical_to_legacy(diffct):
    g = geometry()
    p = SimpleNamespace(du=14.56, dv=12.)
    old = projector(g, p, apply_ffs=False)
    missing = projector(g, p)
    zeros = projector(g, SimpleNamespace(du=p.du, dv=p.dv, dangles=np.zeros(48),
                                        dz=np.zeros(48), drho=np.zeros(48)))
    for expected, actual, zero in zip(old._trajectory, missing._trajectory, zeros._trajectory):
        assert torch.equal(expected, actual)
        assert torch.equal(expected, zero)
    angles = torch.tensor(g.source_pos + g.lambda_0, dtype=torch.float64)
    nominal = torch.stack((570 * angles.cos(), 570 * angles.sin(),
                           torch.tensor(g.gantry_movements)), 1).float()
    assert torch.equal(missing._trajectory[0], nominal)


@pytest.mark.parametrize("reverse", [False, True])
def test_ffs_order_axes_and_fixed_detector(diffct, reverse):
    g = geometry()
    g.ffs_reverse_views = reverse
    p = SimpleNamespace(du=14.56, dv=12., dangles=np.linspace(-.0006, .0006, 48),
                        dz=np.linspace(-.3, .3, 48), drho=np.linspace(-.1, .1, 48))
    nominal = projector(g, p, apply_ffs=False)
    corrected = projector(g, p)
    order = slice(None, None, -1) if reverse else slice(None)
    phi = g.source_pos + g.lambda_0 + p.dangles[order]
    rho = 570 + p.drho[order]
    expected = np.stack((rho * np.cos(phi), rho * np.sin(phi),
                         g.gantry_movements - p.dz[order]), 1)
    torch.testing.assert_close(corrected._trajectory[0], torch.tensor(expected).float())
    for old, new in zip(nominal._trajectory[1:], corrected._trajectory[1:]):
        assert torch.equal(old, new)


@pytest.mark.parametrize("values", [np.zeros(3), np.full(48, np.nan)])
def test_bad_ffs_is_rejected(diffct, values):
    with pytest.raises(ValueError, match="FFS dangles"):
        projector(geometry(), SimpleNamespace(du=14.56, dv=12., dangles=values))


def test_shared_source_matches_calibration_convention():
    phi = torch.tensor([.2, .8], dtype=torch.float64)
    shift = torch.tensor([.0006, -.0006], dtype=torch.float64)
    z = torch.tensor([1., 2.], dtype=torch.float64)
    actual = shifted_source(570., phi + torch.pi / 2, z, shift, .3, .1)
    expected = torch.stack((-570.1 * (phi + shift).sin(),
                            570.1 * (phi + shift).cos(), z + .3), 1)
    torch.testing.assert_close(actual, expected)


def test_grid_crop_and_legacy_extent():
    g = geometry()
    grid, old = solver_grid(g), solver_grid(g, padded=False)
    assert old.shape == (6, 6, 6)
    assert old.padding_zyx == [[0, 0], [0, 0], [0, 0]]
    assert all(new > before for new, before in zip(grid.shape, old.shape))
    z = grid.z_start + (torch.arange(grid.shape[0]) + .5) * grid.step
    volume = z[:, None, None].expand(grid.shape)
    cropped = resample_to_slices(volume[:, grid.image_y, grid.image_x],
                                 grid.z_start, grid.step, g.z_coord)
    assert cropped.shape == (6, 6, 6)
    torch.testing.assert_close(cropped[:, 0, 0], torch.tensor(g.z_coord).float())


def test_legacy_nonintegral_z_depth():
    g = geometry()
    g.z_coord = (np.arange(6) - 2.5) * 17.
    old = solver_grid(g, padded=False)
    assert old.shape == (5, 6, 6)
    assert old.center[2] == 0.
    assert old.z_start == -51.


def test_cli_defaults_and_legacy_flags():
    from KatNet.baseline import recon_cgls, recon_sirt

    for module in (recon_cgls, recon_sirt):
        parser = module.build_parser()
        args = parser.parse_args(["--proj-folder", "unused"])
        assert not args.no_ffs and not args.image_grid
        args = parser.parse_args(["--proj-folder", "unused", "--no-ffs", "--image-grid"])
        assert args.no_ffs and args.image_grid


def test_cgls_shares_ffs_arrays(monkeypatch):
    from KatNet.baseline import recon_cgls

    g = geometry()
    p = SimpleNamespace(du=14.56, dv=12., dangles=np.arange(48),
                        dz=np.ones(48), drho=np.zeros(48))
    scan = np.zeros((48, 8, 48), dtype=np.float32)
    monkeypatch.setattr(recon_cgls, "load_scan", lambda _: (scan, None, g, p))
    measured, shared, detector = recon_cgls._load_and_share(None, 0, torch.device("cpu"))
    assert measured.shape == (48, 48, 8)
    assert shared.ffs_reverse_views
    for name in ("dangles", "dz", "drho"):
        np.testing.assert_array_equal(getattr(detector, name), getattr(p, name))


def residual(operator, b, diffct, iterations=60):
    result = diffct.cgls(operator, b, iterations=iterations, rtol=0.)
    return float(torch.linalg.vector_norm(b - operator.project(result.volume)) /
                 torch.linalg.vector_norm(b))


def test_ffs_aware_cgls_fits_better(diffct):
    g = geometry()
    sign = (-1.) ** np.arange(48)
    p = SimpleNamespace(du=14.56, dv=12., dangles=sign * .0006, dz=sign * .3,
                        drho=sign * .05)
    aware, ignoring = projector(g, p), projector(g, p, apply_ffs=False)
    z, y, x = torch.meshgrid(*[(torch.arange(16) - 7.5) * 25.] * 3, indexing="ij")
    phantom = (((x / 140)**2 + (y / 115)**2 + (z / 170)**2) < 1).float() * .02
    b = aware.project(phantom)
    good, bad = residual(aware, b, diffct), residual(ignoring, b, diffct)
    print(f"FFS CGLS60: aware={good:.6g}, ignored={bad:.6g}")
    assert good < .5 * bad


def test_padded_cgls_fits_exterior_phantom(diffct):
    g = geometry()
    p = SimpleNamespace(du=14.56, dv=12.)
    grid = solver_grid(g)
    padded, small = projector(g, p, grid), projector(g, p, solver_grid(g, padded=False))
    axes = [torch.arange(size) * grid.step + float(center) - (size - 1) * grid.step / 2
            for size, center in zip(grid.shape, grid.center[::-1])]
    z, y, x = torch.meshgrid(*axes, indexing="ij")
    phantom = (((x / 140)**2 + (y / 115)**2 + (z / 150)**2) < 1).float() * .02
    b = padded.project(phantom)
    unsupported = small.project(torch.ones(small.volume_shape)) == 0
    floor = float(torch.linalg.vector_norm(b[unsupported]) / torch.linalg.vector_norm(b))
    good, bad = residual(padded, b, diffct), residual(small, b, diffct)
    print(f"Grid CGLS60: padded={good:.6g}, image={bad:.6g}, image lower bound={floor:.6g}")
    assert good < .02
    assert bad > .1
    assert floor > .1
    assert good < .1 * bad


def test_zero_measurements(diffct):
    operator = projector(geometry(), SimpleNamespace(du=14.56, dv=12.))
    result = diffct.cgls(operator, torch.zeros(operator.projection_shape), iterations=2)
    assert result.iterations == 0
    assert torch.count_nonzero(result.volume) == 0
