"""Known-answer tests of the two-helix flying-focal-spot geometry."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from KatNet.baseline.recon_kat import reconstruct_volume
from KatNet.dataset.focal_spot import shifted_source
from KatNet.dataset.ffs_helix import (
    FocalSpotGeometryError, _matched_kernel, _resample, _smooth, check_alternating_offsets, check_uniform_helix, edge_report,
    physical_coordinates, resampling_indices, sub_helices, sub_helix_geometry, view_offsets,
)
from KatNet.layers.weighting import _build_wk_index_map

C002 = (0.0003331, -0.66, 5.45)          # dphi [rad], dz [mm], drho [mm] of the shifted focal position
C002_EVEN = (0.0003361, 0.0, 0.0)
SOD, SDD, PITCH = 595.0, 1085.6, 34.43


def scan(views=64, per_turn=1152, rows=64, cols=736, dv=1.0947, du=1.2858, col_center=369.625,
         lambda_0=0.3, direction=-1, grid_center=(0.0, 0.0, 0.0), grid=(8, 8, 8), voxel=1.0):
    """Geometry as ``build_geometry_dict`` makes it; the grid is centred on the middle view's height."""
    delta_s = direction * 2 * math.pi / per_turn
    source_pos = delta_s * np.arange(views, dtype=np.float64)
    psize_u = du / SDD
    col_coords = psize_u * (np.arange(cols) + 1 - col_center)
    col_coords = -col_coords[::-1]
    row_coords = dv * (np.arange(rows) + 1 - (rows + 1) / 2)
    alpha_m = psize_u * cols / 2
    m = int(0.5 * rows * (1 + (math.pi / 2 + alpha_m) * math.tan(alpha_m)))
    turn = PITCH / (2 * math.pi)
    z_mid = turn * (lambda_0 + source_pos[views // 2])
    axes = [c + voxel * (np.arange(n) - (n - 1) / 2) for c, n in zip(grid_center, grid)]
    return SimpleNamespace(
        detector_mode="curve", detector_rows=rows, detector_cols=cols,
        detector_psize_u=np.float32(psize_u), detector_psize_w=np.float32(dv), detector_rows_center=(rows + 1) / 2,
        col_coords=col_coords.astype(np.float32), row_coords=row_coords.astype(np.float32),
        cf1_col_coords=(col_coords + 0.5 * psize_u).astype(np.float32), cf1_row_coords=row_coords.astype(np.float32),
        total_projs=views, projections_per_2pi=per_turn, sod=np.float32(SOD), sdd=np.float32(SDD),
        lambda_0=np.float32(lambda_0), delta_s=np.float32(delta_s), pitch_per_turn_orig=np.float32(PITCH),
        gantry_begin_z=np.float32(turn * lambda_0), gantry_movements=(turn * source_pos).astype(np.float32),
        source_pos=source_pos.astype(np.float32),
        psi_list=(np.linspace(-math.pi / 2 - alpha_m, math.pi / 2 + alpha_m, 2 * m + 1)).astype(np.float32),
        td_smoothing=np.float32(0.6), hu_factor=np.float32(0.0192), flip_x_direction=False,
        x_coord=axes[0].astype(np.float32), y_coord=axes[1].astype(np.float32),
        z_coord=(z_mid + axes[2]).astype(np.float32), z_mid=z_mid)


def alternating(views, odd=C002, even=C002_EVEN):
    offsets = np.tile(np.asarray(even, dtype=np.float64), (views, 1))
    offsets[1::2] = odd
    return offsets


def frames(g, offsets=None):
    """World positions, written out independently of the module: nominal focus, source, view axes."""
    angle = torch.as_tensor(np.asarray(g.source_pos, np.float64) + float(g.lambda_0))
    z = torch.as_tensor(np.asarray(g.gantry_movements, np.float64) + float(g.gantry_begin_z))
    nominal = torch.stack((SOD * angle.cos(), SOD * angle.sin(), z), 1)
    source = nominal
    if offsets is not None:
        o = torch.as_tensor(offsets)
        source = shifted_source(SOD, angle, z, o[:, 0], -o[:, 1], o[:, 2])
    zero = torch.zeros_like(angle)
    inward = torch.stack((-angle.cos(), -angle.sin(), zero), 1)
    tangent = torch.stack((-angle.sin(), angle.cos(), zero), 1)
    return nominal, source, inward, tangent


def physical_pixels(g, nominal, inward, tangent):
    """``(views, rows, cols, 3)`` positions of the detector pixels, a cylinder about the nominal focus."""
    beta = torch.as_tensor(np.asarray(g.col_coords, np.float64))
    row = torch.as_tensor(np.asarray(g.row_coords, np.float64))
    in_plane = inward[:, None, :] * beta.cos()[None, :, None] + tangent[:, None, :] * beta.sin()[None, :, None]
    return (nominal[:, None, None, :] + SDD * in_plane[:, None, :, :]
            + torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64) * row[None, :, None, None])


def line_distance(source, pixels, point):
    direction = pixels - source
    direction = direction / direction.norm(dim=-1, keepdim=True)
    to_point = torch.as_tensor(point, dtype=torch.float64) - source
    along = (to_point * direction).sum(-1)
    return torch.sqrt(torch.clamp((to_point * to_point).sum(-1) - along * along, min=0.0))


def sphere_projection(g, offsets, centre, radius, mu=0.0192):
    nominal, source, inward, tangent = frames(g, offsets)
    distance = line_distance(source[:, None, None, :], physical_pixels(g, nominal, inward, tangent), centre)
    return (2.0 * mu * torch.sqrt(torch.clamp(radius ** 2 - distance ** 2, min=0.0))).float()


def grid_shift(sub, g):
    """How far the sub-helix moved the image grid: plane k of the volume is still plane k of ``g``."""
    shift = np.asarray(sub.z_coord, np.float64) - np.asarray(g.z_coord, np.float64)
    assert np.ptp(shift) < 1e-5
    return float(shift.mean())


def virtual_pixels(sub, g):
    """World positions of the pixels of a sub-helix geometry, as the Katsevich backprojection places them."""
    angle = torch.as_tensor(np.asarray(sub.source_pos, np.float64) + float(sub.lambda_0))
    z = torch.as_tensor(np.asarray(sub.gantry_movements, np.float64) + float(sub.gantry_begin_z)) - grid_shift(sub, g)
    source = torch.stack((float(sub.sod) * angle.cos(), float(sub.sod) * angle.sin(), z), 1)
    zero = torch.zeros_like(angle)
    inward = torch.stack((-angle.cos(), -angle.sin(), zero), 1)
    tangent = torch.stack((-angle.sin(), angle.cos(), zero), 1)
    beta = torch.as_tensor(np.asarray(sub.col_coords, np.float64))
    row = torch.as_tensor(np.asarray(sub.row_coords, np.float64))
    in_plane = inward[:, None, :] * beta.cos()[None, :, None] + tangent[:, None, :] * beta.sin()[None, :, None]
    return source, (source[:, None, None, :] + float(sub.sdd) * in_plane[:, None, :, :]
                    + torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64) * row[None, :, None, None])


def test_zero_offsets_are_the_identity():
    g = scan(views=8, rows=8, cols=48)
    col_index, row_index = resampling_indices(g, (0.0, 0.0, 0.0))
    assert torch.allclose(col_index, torch.arange(48, dtype=torch.float64).expand(8, 48), atol=1e-4)
    assert torch.allclose(row_index, torch.arange(8, dtype=torch.float64)[:, None].expand(8, 48), atol=1e-4)
    sinogram = torch.rand(8, 8, 48)
    parts = sub_helices(sinogram, g, alternating(8), mode="split")
    for parity, part in enumerate(parts):
        assert torch.equal(part.sinogram, sinogram[parity::2])
        assert part.offsets == (0.0, 0.0, 0.0)
        assert part.report["column_flagged"] == [] and part.report["row_flagged_samples"] == 0
        assert float(part.geometry.sod) == SOD and float(part.geometry.delta_s) == 2 * float(g.delta_s)
        assert np.array_equal(part.geometry.z_coord, g.z_coord)


@pytest.mark.parametrize("offset", [C002, (0.01, -0.66, 5.45)])
def test_resampled_gaussian_equals_its_source_centred_projection(offset):
    g = scan(views=4)
    offsets = alternating(4, odd=offset)
    nominal, source, inward, tangent = frames(g, offsets)
    centre, sigma = (90.0, -40.0, float(nominal[1, 2]) + 4.0), 20.0
    blob = lambda distance: math.sqrt(2 * math.pi) * sigma * torch.exp(-distance ** 2 / (2 * sigma ** 2))
    physical = blob(line_distance(source[1], physical_pixels(g, nominal, inward, tangent)[1], centre))
    sub = sub_helix_geometry(g, np.array([1, 3]), offset)
    virtual_source, pixels = virtual_pixels(sub, g)
    assert torch.allclose(virtual_source[0], source[1], atol=2e-3)
    expected = blob(line_distance(virtual_source[0], pixels[0], centre))
    col_index, row_index = resampling_indices(g, offset)
    resampled = _resample(physical[None].float(), col_index, row_index)[0].double()
    inside = (col_index >= 0) & (col_index <= 735) & (row_index >= 0) & (row_index <= 63)
    assert float(expected.max()) > 0.9 * math.sqrt(2 * math.pi) * sigma
    assert float((resampled - expected)[inside].abs().max()) <= 0.005 * float(expected.max())


@pytest.fixture
def projectors():
    pytest.importorskip("diffct")
    from KatNet.baseline.recon_sirt import build_projector

    def make(g, offsets):
        parser = SimpleNamespace(du=1.2858, dv=1.0947, dangles=offsets[:, 0], dz=offsets[:, 1], drho=offsets[:, 2])
        build = lambda **kw: build_projector(g, parser, (8, 8, 8), 1.0, np.zeros(3), torch.device("cpu"),
                                             backend="torch", **kw)._trajectory
        return [[t.double() for t in build(apply_ffs=flag)] for flag in (False, True)]
    return make


def exported_pixels(g, nominal, detector, u_axis, v_axis):
    """Pixel positions of ``build_projector``'s detector: its centre, axes and curved surface."""
    cols, rows = int(g.detector_cols), int(g.detector_rows)
    gamma = (torch.arange(cols, dtype=torch.float64) - (cols - 1) / 2) * float(g.detector_psize_u)
    v = (torch.arange(rows, dtype=torch.float64) - (rows - 1) / 2) * float(g.detector_psize_w)
    normal = torch.linalg.cross(u_axis, v_axis)
    bend = math.copysign(SDD, float(torch.dot(normal, nominal - detector)))
    return (detector + SDD * gamma.sin()[None, :, None] * u_axis + v[:, None, None] * v_axis
            + bend * (1 - gamma.cos())[None, :, None] * normal)


@pytest.mark.parametrize("offset", [(0.0, 0.0, 0.0), C002, (0.01, -0.66, 5.45)])
def test_virtual_detector_is_the_scaled_rotated_physical_detector(projectors, offset):
    g = scan(views=8)
    offsets = alternating(8, odd=offset, even=(offset[0], 0.0, 0.0))
    (nominal, detector, u_axis, v_axis), (source, *_) = projectors(g, offsets)
    views = np.arange(1, 8, 2)
    sub = sub_helix_geometry(g, views, offset)
    virtual_source, pixels = virtual_pixels(sub, g)
    cos, sin = math.cos(offset[0]), math.sin(offset[0])
    rotation = torch.tensor([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    for j, view in enumerate(views):
        exported = exported_pixels(g, nominal[view], detector[view], u_axis[view], v_axis[view])
        expected = source[view] + ((exported - nominal[view]) @ rotation.T) * (SDD + offset[2]) / SDD
        assert torch.allclose(virtual_source[j], source[view], atol=1e-3)
        assert float((pixels[j] - expected).abs().max()) <= 1e-3


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("offset", [C002, (0.01, -0.66, 5.45)])
def test_resampling_agrees_with_build_projector(projectors, offset, direction):
    g = scan(views=8, direction=direction)
    offsets = alternating(8, odd=offset, even=(offset[0], 0.0, 0.0))
    (nominal, detector, u_axis, v_axis), (source, *_) = projectors(g, offsets)
    views = np.arange(1, 8, 2)
    sub = sub_helix_geometry(g, views, offset)
    generator = torch.Generator().manual_seed(0)
    points = (torch.rand(200, 3, generator=generator, dtype=torch.float64) - 0.5) * torch.tensor([340.0, 340.0, 8.0])
    for j, view in enumerate(views):
        point = points + torch.tensor([0.0, 0.0, float(nominal[view, 2])])
        # the virtual pixel, with the formulas of the Katsevich backprojection on the sub-helix geometry
        angle = float(sub.lambda_0) + float(sub.source_pos[j])
        z_source = float(sub.gantry_begin_z) + float(sub.gantry_movements[j])
        depth = float(sub.sod) - point[:, 0] * math.cos(angle) - point[:, 1] * math.sin(angle)
        beta = torch.atan((-point[:, 0] * math.sin(angle) + point[:, 1] * math.cos(angle)) / depth)
        row = float(sub.sdd) / depth * beta.cos() * (point[:, 2] + grid_shift(sub, g) - z_source)
        physical_beta, physical_row = physical_coordinates(g, offset, beta, row)
        col_index = (physical_beta - float(g.col_coords[0])) / float(g.detector_psize_u)
        row_index = (physical_row - float(g.row_coords[0])) / float(g.detector_psize_w)
        # the physical pixel, from the positions build_projector exports
        ray = point - source[view]
        offset_xy = (source[view] - nominal[view])[:2]
        a = (ray[:, :2] ** 2).sum(1)
        b = 2 * (ray[:, :2] * offset_xy).sum(1)
        c = (offset_xy ** 2).sum() - SDD ** 2
        hit = source[view] + ((-b + torch.sqrt(b * b - 4 * a * c)) / (2 * a))[:, None] * ray
        centre_ray = detector[view] - nominal[view]
        centre_ray = torch.cat((centre_ray[:2], torch.zeros(1, dtype=torch.float64))) / centre_ray[:2].norm()
        relative = hit - nominal[view]
        gamma = torch.atan2(relative @ u_axis[view], relative @ centre_ray)
        expected_col = gamma / float(g.detector_psize_u) + (int(g.detector_cols) - 1) / 2
        expected_row = ((hit - detector[view]) @ v_axis[view]) / float(g.detector_psize_w) + (int(g.detector_rows) - 1) / 2
        seen = (expected_col > 0) & (expected_col < 735) & (expected_row > 0) & (expected_row < 63)
        assert int(seen.sum()) > 50
        assert float((col_index - expected_col)[seen].abs().max()) <= 0.01
        assert float((row_index - expected_row)[seen].abs().max()) <= 0.01


def reconstruct(sinogram, g, device="cpu"):
    args = SimpleNamespace(ffs="nominal", filter_name="none", cf5_col_chunk=128, backproject_lambda_chunk_size=16,
                           lambda_range_method="pi_line", z_chunk_size=4, cf_batch_size=128, save_rebin_map=False)
    return reconstruct_volume(sinogram, (len(g.z_coord),) * 1 + (len(g.y_coord), len(g.x_coord)), g, args,
                              torch.device(device))


def centroid(volume, g):
    weight = volume.clamp(min=0).double()
    axes = torch.meshgrid(torch.as_tensor(g.z_coord).double(), torch.as_tensor(g.y_coord).double(),
                          torch.as_tensor(g.x_coord).double(), indexing="ij")
    z, y, x = (float((weight * axis).sum() / weight.sum()) for axis in axes)
    return np.array([x, y, z])


@pytest.mark.parametrize("dphi", [None, 0.01])
def test_sub_helix_reconstructs_a_sphere_where_it_is(tmp_path, monkeypatch, dphi):
    monkeypatch.chdir(tmp_path)
    g = scan(views=2304, rows=32, cols=368, dv=2.1894, du=2.5716, col_center=184.8125,
             grid_center=(100.0, -60.0, 10.0), grid=(24, 24, 16))
    odd = C002 if dphi is None else (dphi, C002[1], C002[2])
    even = C002_EVEN if dphi is None else (dphi, 0.0, 0.0)
    offsets = alternating(2304, odd=odd, even=even)
    truth = np.array([100.0, -60.0, g.z_mid + 10.0])
    sinogram = sphere_projection(g, offsets, truth, 6.0)
    for part in sub_helices(sinogram, g, offsets):
        volume = reconstruct(part.sinogram, part.geometry)
        assert float(volume.max()) > 0.8 * 0.0192
        error = centroid(volume, g) - truth  # the volume is on the grid of the scan, not of the sub-helix
        assert np.abs(error).max() <= 0.19, (part.offsets, error)
    if dphi is not None:
        # the nominal helix puts the sphere about dphi * radius = 1.2 mm away: the test can see a wrong dphi
        assert np.abs(centroid(reconstruct(sinogram, g), g) - truth).max() > 0.5


def test_two_helix_mode_averages_the_sub_helices(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    g = scan(views=2304, rows=32, cols=368, dv=2.1894, du=2.5716, col_center=184.8125,
             grid_center=(100.0, -60.0, 10.0), grid=(24, 24, 16))
    offsets = alternating(2304)
    sinogram = sphere_projection(g, offsets, (100.0, -60.0, g.z_mid + 10.0), 6.0)
    parser = SimpleNamespace(dangles=offsets[:, 0], dz=offsets[:, 1], drho=offsets[:, 2])
    args = SimpleNamespace(ffs="two-helix", filter_name="none", cf5_col_chunk=128, backproject_lambda_chunk_size=16,
                           lambda_range_method="pi_line", z_chunk_size=4, cf_batch_size=128, save_rebin_map=False)
    shape = (len(g.z_coord), len(g.y_coord), len(g.x_coord))
    volume = reconstruct_volume(sinogram, shape, g, args, torch.device("cpu"), proj_parser=parser)
    parts = [reconstruct(part.sinogram, part.geometry) for part in sub_helices(sinogram, g, offsets)]
    assert torch.allclose(volume, 0.5 * (parts[0] + parts[1]), atol=1e-7)
    args.ffs = "split"
    split = reconstruct_volume(sinogram, shape, g, args, torch.device("cpu"))
    halves = [reconstruct(part.sinogram, part.geometry) for part in sub_helices(sinogram, g, offsets, mode="split")]
    assert torch.allclose(split, 0.5 * (halves[0] + halves[1]), atol=1e-7)
    args.ffs = "split-smoothed"
    smoothed = reconstruct_volume(sinogram, shape, g, args, torch.device("cpu"), proj_parser=parser)
    control = [reconstruct(part.sinogram, part.geometry)
               for part in sub_helices(sinogram, g, offsets, mode="split-smoothed")]
    assert torch.allclose(smoothed, 0.5 * (control[0] + control[1]), atol=1e-7)
    assert not torch.allclose(smoothed, split, atol=1e-5)
    with pytest.raises(ValueError):
        reconstruct_volume(sinogram, shape, g, SimpleNamespace(ffs="other"), torch.device("cpu"))
    args.ffs = "two-helix"
    parser.angles, parser.z_positions = np.arange(2304.0) ** 2, np.arange(2304.0)
    with pytest.raises(FocalSpotGeometryError, match="Not a uniform helix"):
        reconstruct_volume(sinogram, shape, g, args, torch.device("cpu"), proj_parser=parser)


@pytest.mark.parametrize("fraction", [0.0, 0.2, 0.5, 0.83])
def test_matched_smoothing_has_the_gain_of_linear_interpolation(fraction):
    b, a = (float(v) for v in _matched_kernel(torch.tensor(fraction, dtype=torch.float64)))
    kernel = np.array([b, a, 1 - 2 * a - 2 * b, a, b])
    linear = np.array([1 - fraction, fraction])
    assert kernel.sum() == pytest.approx(1.0, abs=1e-12)
    assert (kernel ** 2).sum() == pytest.approx((linear ** 2).sum(), abs=1e-12)        # white-noise gain
    omega = np.linspace(0.0, 0.5 * np.pi, 9)
    response = kernel[2] + 2 * kernel[1] * np.cos(omega) + 2 * kernel[0] * np.cos(2 * omega)
    target = np.abs(linear[0] + linear[1] * np.exp(1j * omega))
    assert np.abs(response - target).max() <= 0.03                                     # up to half Nyquist
    assert abs((response - target)[1]) <= 2e-4                                         # second order at low frequency


def test_smoothing_control_does_not_move_the_views():
    g = scan(views=8)
    generator = torch.Generator().manual_seed(1)
    sinogram = torch.randn(8, 64, 736, generator=generator)
    offsets = alternating(8)
    control = sub_helices(sinogram, g, offsets, mode="split-smoothed")
    moved = sub_helices(sinogram, g, offsets)
    for parity in (0, 1):
        part = control[parity]
        assert part.offsets == (0.0, 0.0, 0.0) and np.array_equal(part.geometry.z_coord, g.z_coord)
        assert float(part.geometry.sod) == SOD
        inner = (slice(None), slice(4, 60), slice(8, 728))
        noise = float(part.sinogram[inner].var() / sinogram[parity::2][inner].var())
        assert noise == pytest.approx(float(moved[parity].sinogram[inner].var() / sinogram[parity::2][inner].var()),
                                      rel=0.03)
        assert noise < (0.95 if parity == 0 else 0.6)
    ramp = torch.arange(736.0).expand(8, 64, 736) + torch.arange(64.0)[None, :, None]
    smooth = _smooth(ramp, *resampling_indices(g, C002))
    assert torch.allclose(smooth[:, 2:-2, 2:-2], ramp[:, 2:-2, 2:-2], atol=1e-3)       # a ramp is not shifted
    with pytest.raises(FocalSpotGeometryError):
        sub_helices(sinogram, g, np.zeros((8, 3)), mode="split-smoothed")


def test_view_offsets_follow_the_view_order():
    parser = SimpleNamespace(dangles=np.arange(4.0), dz=np.arange(4.0) + 10, drho=np.arange(4.0) + 20)
    assert np.array_equal(view_offsets(parser, 4)[:, 1], [10, 11, 12, 13])
    assert np.array_equal(view_offsets(parser, 4, reverse_views=True)[:, 2], [23, 22, 21, 20])
    assert not view_offsets(SimpleNamespace(), 4).any()
    with pytest.raises(ValueError):
        view_offsets(parser, 5)


def test_header_checks():
    check_alternating_offsets(alternating(16))
    for broken in (np.zeros((16, 3)), alternating(16) + np.linspace(0, 0.01, 16)[:, None] * [0, 1, 0],
                   alternating(16) + np.linspace(0, 1e-4, 16)[:, None] * [1, 0, 0]):
        with pytest.raises(FocalSpotGeometryError):
            check_alternating_offsets(broken)
    period_3 = np.zeros((18, 3))
    period_3[::3] = C002
    with pytest.raises(FocalSpotGeometryError):
        check_alternating_offsets(period_3)
    angle = -0.00545415 * np.arange(64) + 1.0
    z = 0.0299 * np.arange(64) + np.round(np.random.default_rng(0).uniform(-0.005, 0.005, 64), 2)
    check_uniform_helix(angle + 100 * math.pi, z)
    with pytest.raises(FocalSpotGeometryError):
        check_uniform_helix(angle + np.where(np.arange(64) == 30, 1e-4, 0.0), z)
    with pytest.raises(FocalSpotGeometryError):
        check_uniform_helix(angle, z + np.where(np.arange(64) > 30, 0.5, 0.0))
    check_uniform_helix(angle, z + np.where(np.arange(64) > 30, 0.5, 0.0), z_tolerance=1.0)


def test_edge_conditions():
    g = scan(views=8)
    report = sub_helices(torch.zeros(8, 64, 736), g, alternating(8), fov_radius=190.0)[1].report
    assert report["condition_1"] and report["condition_2"]
    assert 0 < len(report["column_flagged"]) <= 6 and set(report["column_flagged"]) <= {0, 1, 2, 733, 734, 735}
    assert len(report["row_flagged_rows"]) == 1 and report["row_flagged_rows"][0] in (0, 63)
    assert report["flagged_ray_radius_min_mm"] > 240
    low, high = report["filtering_row_range"]
    assert 5 < low < high < 58
    # the row range is that of the pipeline's own filtering lines
    sub = sub_helix_geometry(g, np.arange(1, 8, 2), C002)
    psi_max = math.pi / 2 + math.asin(190.0 / float(sub.sod))
    psi = np.asarray(sub.psi_list)
    psi = np.concatenate((psi[np.abs(psi) <= psi_max], [-psi_max, psi_max]))
    keep = np.setdiff1d(np.arange(736), report["column_flagged"])
    lines = _build_wk_index_map("curve", sub.col_coords[keep], psi[np.abs(psi) > 1e-6], float(sub.sdd), float(sub.sod),
                                float(sub.pitch_per_turn_orig), float(sub.detector_psize_w), 64, len(keep), 32.5,
                                save_plot=False, dtype=torch.float64)
    shifted = _build_wk_index_map("curve", sub.cf1_col_coords[keep], psi[np.abs(psi) > 1e-6], float(sub.sdd),
                                  float(sub.sod), float(sub.pitch_per_turn_orig), float(sub.detector_psize_w), 64,
                                  len(keep), 32.5, save_plot=False, dtype=torch.float64)
    assert min(float(lines.min()), float(shifted.min())) == pytest.approx(low, abs=2e-2)
    assert max(float(lines.max()), float(shifted.max())) == pytest.approx(high, abs=2e-2)
    with pytest.raises(FocalSpotGeometryError, match="condition 1 False"):
        sub_helices(torch.zeros(8, 64, 736), g, alternating(8), fov_radius=255.0)
    # With exact row-centered filtering lines (center at 0.5*(rows-1)=31.5),
    # filtering_row_range reaches 49.56; a -15.0 mm shift flags row 50 and fails condition 2.
    wide = alternating(8, odd=(C002[0], -15.0, C002[2]))
    with pytest.raises(FocalSpotGeometryError, match="condition 2 False"):
        sub_helices(torch.zeros(8, 64, 736), g, wide, fov_radius=190.0)
    assert not sub_helices(torch.zeros(8, 64, 736), g, wide, fov_radius=190.0, strict=False)[1].report["condition_2"]


def test_sub_helix_needs_the_pipeline_helix():
    g = scan(views=8, rows=8, cols=48)
    g.gantry_begin_z = np.float32(float(g.gantry_begin_z) + 1.0)
    with pytest.raises(FocalSpotGeometryError):
        sub_helix_geometry(g, np.arange(0, 8, 2), C002)
    with pytest.raises(FocalSpotGeometryError):
        sub_helix_geometry(scan(views=8, rows=8, cols=48), np.arange(0, 8, 3), C002)
