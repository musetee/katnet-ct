"""Regression tests covering the 6 arXiv peer-review audit fixes across KatNet and katnet_diffct."""

from __future__ import annotations

import math
import struct
from types import SimpleNamespace

import numpy as np
import pydicom
import pytest
import torch
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from KatNet.baseline.rebinning import rebin_helical_to_fan_beam_torch
from KatNet.baseline.recon_fdk import backproject_helical_fdk, filter_all_projections
from KatNet.baseline.recon_pwls_huber import (
    build_parser as build_pwls_parser,
    compute_statistical_weights,
    reconstruct_pwls_huber_diffct,
)
from KatNet.baseline.recon_rebin_fanbeam_curved import (
    curved_fanbeam_backprojection_torch,
    parse_args as parse_curved_fbp_args,
    ramp_filter_curved_sinogram,
)
from KatNet.baseline.recon_sirt import solver_grid
from KatNet.dataset.ffs_helix import sub_helix_geometry
from KatNet.dataset.geometry import build_geometry_dict
from KatNet.dataset.read_img import read_dicom_img_geometry
from KatNet.dataset.read_proj import (
    compute_signed_helical_pitch,
    extract_dicom_datahead_to_proj_parser,
)
from KatNet.dataset.scanner_cards import select_scanner_card
from KatNet.dataset.scanner_cards.calibration import GeometryCalibration, NEUTRAL_CALIBRATION
from KatNet.train.cf1_learnable import LearnableCF1Derivative
from katnet_diffct import KatsevichPlan
from katnet_diffct.filtering import cf1_derivative_curve, cf1_derivative_flat, cf345_filter
from katnet_diffct.pi_line import find_lambda_range_by_pi_line


def _make_ctpd_header(
    *,
    manufacturer: str = "SIEMENS",
    rows_nu: int = 16,
    cols_nv: int = 8,
    du: float = 1.2858,
    dv: float = 1.0947,
    center_uv: tuple[float, float] = (8.5, 4.5),
    rotview: int = 36,
    phi: float = 0.0,
    z_d: float = 0.0,
    dso: float = 595.0,
    dsd: float = 1085.6,
    ffs_mode: str = "NONE",
    dphi: float = 0.0,
    dz: float = 0.0,
    drho: float = 0.0,
    tube_current_ma: float | None = None,
    photon_stats: np.ndarray | None = None,
) -> Dataset:
    ds = Dataset()
    ds.Manufacturer = manufacturer
    ds.Rows = int(rows_nu)
    ds.Columns = int(cols_nv)
    ds.RescaleSlope = 1.0
    ds.RescaleIntercept = 0.0
    ds.add_new(0x7029100B, "OB", b"CYLINDRICAL")
    ds.add_new(0x70291002, "UN", struct.pack("<f", float(du)))
    ds.add_new(0x70291006, "UN", struct.pack("<f", float(dv)))
    ds.add_new(0x70311033, "UN", struct.pack("<2f", float(center_uv[0]), float(center_uv[1])))
    ds.add_new(0x70331013, "UN", int(rotview).to_bytes(2, byteorder="little", signed=False))
    ds.add_new(0x70311001, "UN", struct.pack("<f", float(phi)))
    ds.add_new(0x70311002, "UN", struct.pack("<f", float(z_d)))
    ds.add_new(0x70311003, "UN", struct.pack("<f", float(dso)))
    ds.add_new(0x70311031, "UN", struct.pack("<f", float(dsd)))
    ds.add_new(0x7033100E, "OB", ffs_mode.encode("utf-8"))
    ds.add_new(0x7033100B, "UN", struct.pack("<f", float(dphi)))
    ds.add_new(0x7033100C, "UN", struct.pack("<f", float(dz)))
    ds.add_new(0x7033100D, "UN", struct.pack("<f", float(drho)))
    ds.add_new(0x70411001, "FL", 0.0192)
    if tube_current_ma is not None:
        ds.XRayTubeCurrent = float(tube_current_ma)
    if photon_stats is not None:
        raw = np.asarray(photon_stats, dtype="<f4").tobytes()
        ds.add_new(0x70331065, "UN", raw)
    return ds


def _write_ct_image_slices(
    folder,
    *,
    patient_position: str = "FFS",
    iop: list[float] | None = None,
    ipp0: tuple[float, float, float] = (-188.5, -188.5, 100.0),
    dz: float = -1.5,
    n_slices: int = 3,
    rows: int = 8,
    cols: int = 8,
    pixel_spacing: tuple[float, float] = (0.75, 0.75),
):
    if iop is None:
        iop = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    for s in range(n_slices):
        path = folder / f"img_{s:03d}.dcm"
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
        ds.SOPClassUID = meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.Manufacturer = "GENERIC"
        ds.ManufacturerModelName = "TestScanner"
        ds.PatientPosition = patient_position
        ds.Rows, ds.Columns = int(rows), int(cols)
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
        ds.PixelRepresentation = 1
        ds.ImagePositionPatient = [float(ipp0[0]), float(ipp0[1]), float(ipp0[2] + s * dz)]
        ds.ImageOrientationPatient = [float(v) for v in iop]
        ds.PixelSpacing = [float(pixel_spacing[0]), float(pixel_spacing[1])]
        ds.SliceThickness = abs(float(dz))
        ds.SmallestImagePixelValue = -1024
        ds.LargestImagePixelValue = 3071
        ds.WindowCenter, ds.WindowWidth = 40.0, 400.0
        ds.TableHeight = 0.0
        ds.RescaleSlope, ds.RescaleIntercept = 1.0, -1024.0
        ds.PixelData = np.zeros(rows * cols, dtype="<i2").tobytes()
        pydicom.dcmwrite(str(path), ds)


# ---------------------------------------------------------------------------
# Issue 1: Curved-detector CB-SSRB 1/cos(alpha) height & oblique length weight
# ---------------------------------------------------------------------------


def test_curved_ssrb_height_and_oblique_cosine_match_exact_geometry():
    dso, dsd = 595.0, 1085.6
    angles_per_2pi, turns = 16, 3
    angles_count = angles_per_2pi * turns
    nu, nv = 41, 64
    alpha = np.linspace(-math.radians(25.0), math.radians(25.0), nu, dtype=np.float32)
    du = float(alpha[1] - alpha[0])
    dv = 1.5
    v_coords = ((np.arange(nv, dtype=np.float32) - (nv - 1) / 2.0) * dv).astype(np.float32)
    pitch = 32.0
    z_pos = (np.arange(angles_count, dtype=np.float32) / angles_per_2pi) * pitch
    # Target slice shifted by delta_z = +6.0 mm above view 16 (z_pos[16] = 32.0)
    z_resampled = np.array([38.0], dtype=np.float32)

    # 1. Encode w * sqrt(D^2 + w^2) / D in the projection so oblique weighting
    #    D / sqrt(D^2 + w^2) leaves pure interpolated detector height w_reb!
    w_grid = v_coords[None, None, :]  # (1, 1, nv)
    stretch = np.sqrt(dsd ** 2 + w_grid ** 2) / dsd
    proj_height_probe = np.broadcast_to(
        (w_grid * stretch).astype(np.float32), (angles_count, nu, nv)
    ).copy()

    reb_h = rebin_helical_to_fan_beam_torch(
        proj_helic=proj_height_probe,
        angles_count=angles_count,
        angles_per_2pi=angles_per_2pi,
        nu=nu,
        nv=nv,
        dsd=dsd,
        dso=dso,
        du=du,
        dv=dv,
        dv_rebinned=1.0,
        pitch=pitch,
        z_pos=z_pos,
        z_resampled=z_resampled,
        u_coords=alpha,
        v_coords=v_coords,
        detector_mode="curve",
        device="cpu",
    )
    # At angle index 0 (closest view 0 with z_source = 0.0, delta_z = +6.0 mm):
    expected_w_reb = (dsd / (dso * np.cos(alpha))) * 6.0
    # Cross-check with flat-detector Noo (1999) eq. (6) projected onto cylinder via w = v * cos(alpha)
    u_flat = dsd * np.tan(alpha)
    v_flat_reb = ((u_flat ** 2 + dsd ** 2) / (dso * dsd)) * 6.0
    np.testing.assert_allclose(expected_w_reb, v_flat_reb * np.cos(alpha), rtol=1e-6)
    np.testing.assert_allclose(reb_h[0, :, 0], expected_w_reb, rtol=2e-4, atol=2e-3)

    # 2. Infinite z-invariant uniform water cylinder: oblique 3D ray integral is
    #    (sqrt(D^2 + w^2) / D) * chord_2d(alpha). Rebinning must recover exact chord_2d(alpha)!
    radius, mu0 = 120.0, 0.0192
    d_perp = dso * np.sin(alpha)
    chord_2d = 2.0 * mu0 * np.sqrt(np.maximum(radius ** 2 - d_perp ** 2, 0.0))
    proj_cyl = (chord_2d[None, :, None] * stretch).astype(np.float32)
    proj_cyl = np.broadcast_to(proj_cyl, (angles_count, nu, nv)).copy()

    reb_cyl = rebin_helical_to_fan_beam_torch(
        proj_helic=proj_cyl,
        angles_count=angles_count,
        angles_per_2pi=angles_per_2pi,
        nu=nu,
        nv=nv,
        dsd=dsd,
        dso=dso,
        du=du,
        dv=dv,
        dv_rebinned=1.0,
        pitch=pitch,
        z_pos=z_pos,
        z_resampled=np.array([28.0, 36.0, 44.0], dtype=np.float32),
        u_coords=alpha,
        v_coords=v_coords,
        detector_mode="curve",
        device="cpu",
    )
    expected_cyl = np.broadcast_to(chord_2d[None, :, None], reb_cyl.shape)
    np.testing.assert_allclose(reb_cyl, expected_cyl, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# Issue 2: Signed pitch for both CW (Delta phi < 0) and CCW (Delta phi > 0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dphi_sign, dz_d_per_turn, expected_pitch",
    [
        (-1.0, +34.435, +34.435),  # CW gantry + foot-to-head (z_D increases) -> right-handed P > 0 (Mayo C002)
        (-1.0, -39.454, -39.454),  # CW gantry + head-to-foot (z_D decreases) -> left-handed P < 0 (Mayo C001)
        (+1.0, -34.435, +34.435),  # CCW gantry + z_D decreases (z_s increases) -> right-handed P > 0
        (+1.0, +39.454, -39.454),  # CCW gantry + z_D increases (z_s decreases) -> left-handed P < 0
    ],
)
def test_signed_pitch_cw_ccw_and_geometry_trajectory(
    tmp_path, dphi_sign: float, dz_d_per_turn: float, expected_pitch: float
):
    rotview = 36
    n_views = 73
    step_phi = dphi_sign * (2.0 * math.pi / rotview)
    phis_unwrapped = 0.7 + np.arange(n_views, dtype=np.float64) * step_phi
    phis_wrapped = np.remainder(phis_unwrapped, 2.0 * math.pi)
    z_d = 15.0 + (np.arange(n_views, dtype=np.float64) / rotview) * dz_d_per_turn

    # Direct helper + view-order reversal invariance
    assert compute_signed_helical_pitch(phis_wrapped, z_d) == pytest.approx(expected_pitch, rel=1e-5)
    assert compute_signed_helical_pitch(phis_wrapped[::-1], z_d[::-1]) == pytest.approx(
        expected_pitch, rel=1e-5
    )

    # End-to-end through DICOM-CT-PD header parser & build_geometry_dict
    headers = [
        _make_ctpd_header(manufacturer="GENERIC", rotview=rotview, phi=float(p), z_d=float(z))
        for p, z in zip(phis_wrapped, z_d)
    ]
    proj_parser = extract_dicom_datahead_to_proj_parser(headers, verbose=False)
    assert proj_parser.pitch == pytest.approx(expected_pitch, rel=1e-5)

    _write_ct_image_slices(tmp_path)
    img_parser = read_dicom_img_geometry(0, 3, str(tmp_path))
    for rev in (False, True):
        geom = build_geometry_dict(
            proj_parser,
            img_parser,
            if_reverse_projection_order=rev,
            calibration=GeometryCalibration(0.0, 0.0, 0.0, 0.0, 0.0),
        )
        assert float(geom["pitch_per_turn_orig"]) == pytest.approx(expected_pitch, rel=1e-5)
        expected_ds_sign = -dphi_sign if rev else dphi_sign
        assert math.copysign(1.0, float(geom["delta_s"])) == expected_ds_sign
        # World source z movement must match -Delta z_D in the chosen view order!
        z_world = -z_d[::-1] if rev else -z_d
        expected_dz_world = z_world - z_world[0]
        np.testing.assert_allclose(geom["gantry_movements"], expected_dz_world, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Issue 3: PWLS-Huber FFS CLI flags & build_projector forwarding
# ---------------------------------------------------------------------------


def test_pwls_huber_ffs_cli_and_projector_forwarding(monkeypatch):
    parser = build_pwls_parser()
    assert not parser.parse_args(["--proj-folder", "p"]).no_ffs
    assert not parser.parse_args(["--proj-folder", "p", "--ffs"]).no_ffs
    assert parser.parse_args(["--proj-folder", "p", "--no-ffs"]).no_ffs
    with pytest.raises(SystemExit):
        parser.parse_args(["--proj-folder", "p", "--ffs", "--no-ffs"])

    import KatNet.baseline.recon_sirt as recon_sirt

    recorded_ffs: list[bool] = []

    class DummyProjector:
        def __init__(self, shape):
            self.shape = shape

        def project(self, v: torch.Tensor) -> torch.Tensor:
            return torch.zeros((4, 8, 4), dtype=v.dtype, device=v.device)

        def backproject(self, s: torch.Tensor) -> torch.Tensor:
            return torch.zeros(self.shape, dtype=s.dtype, device=s.device)

    def fake_build_projector(geom, p, vol_shape, vox_size, center, dev, *, apply_ffs=True, **kw):
        recorded_ffs.append(bool(apply_ffs))
        return DummyProjector(vol_shape)

    monkeypatch.setattr(recon_sirt, "build_projector", fake_build_projector)
    g = SimpleNamespace(
        sod=570.0,
        sdd=1040.0,
        detector_rows=4,
        detector_cols=8,
        col_coords=(np.arange(8) - 3.5) * 0.02,
        row_coords=(np.arange(4) - 1.5) * 2.0,
        source_pos=np.linspace(0.0, 2.0 * math.pi, 4, endpoint=False),
        lambda_0=0.0,
        gantry_movements=np.linspace(-4.0, 4.0, 4),
        gantry_begin_z=0.0,
        detector_mode="curve",
        phantom_voxel_size_xy=4.0,
        phantom_voxel_size_z=4.0,
        x_coord=np.array([-2.0, 2.0], dtype=np.float32),
        y_coord=np.array([-2.0, 2.0], dtype=np.float32),
        z_coord=np.array([-2.0, 2.0], dtype=np.float32),
    )
    sino = np.zeros((4, 4, 8), dtype=np.float32)
    _, info_default = reconstruct_pwls_huber_diffct(
        sino, g, SimpleNamespace(), device="cpu", iterations=1, padded=False
    )
    _, info_disabled = reconstruct_pwls_huber_diffct(
        sino, g, SimpleNamespace(), device="cpu", iterations=1, padded=False, apply_ffs=False
    )
    assert recorded_ffs == [True, False]
    assert info_default["ffs_enabled"] is True
    assert info_disabled["ffs_enabled"] is False


# ---------------------------------------------------------------------------
# Issue 4: Scale-invariant infinity-norm PI-line Newton stopping
# ---------------------------------------------------------------------------


def test_pi_line_newton_infinity_norm_converges_fast_on_large_float32_grid():
    sod, pitch = 595.0, 34.435
    h = pitch / (2.0 * math.pi * sod)
    theta_all = torch.linspace(-4.0 * math.pi, 4.0 * math.pi, 2304, dtype=torch.float32)
    delta_s = float(theta_all[1] - theta_all[0])
    # 256 x 256 x 4 = 262,144 clinical-FOV float32 voxels (where sum(|res|) > 1e-3 forever!)
    x = torch.linspace(-200.0, 200.0, 256, dtype=torch.float32)
    y = torch.linspace(-200.0, 200.0, 256, dtype=torch.float32)
    z = torch.linspace(-6.0, 6.0, 4, dtype=torch.float32)

    s0, e0, w_fast = find_lambda_range_by_pi_line(
        x=x, y=y, z=z, h=h, R=sod, delta_s=delta_s, lambda_0=0.0,
        theta_all=theta_all, total_projs=int(theta_all.numel()), tol=1e-6, maxiter=8,
    )
    s1, e1, w_ref = find_lambda_range_by_pi_line(
        x=x, y=y, z=z, h=h, R=sod, delta_s=delta_s, lambda_0=0.0,
        theta_all=theta_all, total_projs=int(theta_all.numel()), tol=0.0, maxiter=40,
    )
    assert (s0, e0) == (s1, e1)
    assert float((w_fast.s_b_p - w_ref.s_b_p).abs().max()) < 1e-6
    assert float((w_fast.s_t_p - w_ref.s_t_p).abs().max()) < 1e-6


# ---------------------------------------------------------------------------
# Issue 5: CF1 boundary padding, Two-Helix FFS R0+drho/D+drho, & solver_grid
# ---------------------------------------------------------------------------


def test_cf1_replicate_boundary_eliminates_truncation_spike():
    views, rows, cols = 8, 12, 32
    ds, du_c, du_f, dw, sdd, sod, pitch = 0.02, 0.015, 15.0, 2.0, 1000.0, 570.0, 36.0
    row_c = (torch.arange(rows, dtype=torch.float64) - (rows - 1) / 2.0) * dw
    col_c = (torch.arange(cols, dtype=torch.float64) - (cols - 1) / 2.0) * du_c
    col_f = (torch.arange(cols, dtype=torch.float64) - (cols - 1) / 2.0) * du_f

    # 1. Constant non-zero laterally truncated projection (g == 4.5 right up to detector edge)
    const_sino = torch.full((views, rows, cols), 4.5, dtype=torch.float64)
    g1_curve_const = cf1_derivative_curve(const_sino, ds, du_c, row_c, sdd)
    g1_flat_const = cf1_derivative_flat(const_sino, ds, du_f, dw, col_f, row_c, sdd)
    assert float(g1_curve_const.abs().max()) < 1e-12
    assert float(g1_flat_const.abs().max()) < 1e-12

    learnable_cf1 = LearnableCF1Derivative(kernel_size_lambda=5, kernel_size_w=1, kernel_size_alpha=5)
    g1_learn_const = learnable_cf1(
        const_sino.float(), delta_s=ds, detector_psize_u=du_c, row_coords=row_c.float(), sdd=sdd
    )
    assert float(g1_learn_const.detach().abs().max().item()) < 5e-5

    # 2. Truncated linear ramp g(lambda, alpha) = 4.5 + a * lambda + c * alpha:
    #    boundary column i = cols - 1 must match interior derivative with zero jump!
    lam = torch.arange(views, dtype=torch.float64) * ds
    a, c = 0.8, -1.4
    L, _, A = torch.meshgrid(lam, row_c, col_c, indexing="ij")
    ramp_sino = 4.5 + a * L + c * A
    g1_ramp = cf1_derivative_curve(ramp_sino, ds, du_c, row_c, sdd)
    expected_row = (a + c) * (sdd / torch.sqrt(sdd ** 2 + row_c ** 2))
    assert torch.allclose(g1_ramp, expected_row[None, :, None].expand_as(g1_ramp), atol=1e-10)

    # Full CF3-CF6 Hilbert filtering on constant non-zero truncated sinogram stays identically zero
    plan = KatsevichPlan.from_geometry(
        detector_mode="curve",
        col_coords=col_c,
        row_coords=row_c,
        detector_psize_u=du_c,
        detector_psize_w=dw,
        sod=sod,
        sdd=sdd,
        pitch_per_turn=pitch,
        dtype=torch.float64,
    )
    g6_const = cf345_filter(g1_curve_const, plan=plan)
    assert float(g6_const.abs().max()) < 1e-12


def test_two_helix_sub_geometry_updates_sod_and_sdd_with_drho():
    sod, sdd, pitch = 595.0, 1085.6, 34.435
    delta_s = 2.0 * math.pi / 1152
    views = 16
    source_pos = delta_s * np.arange(views, dtype=np.float64)
    turn = pitch / (2.0 * math.pi)
    rows, cols, dw, du_rad = 64, 736, 1.0947, 1.2858 / sdd
    g = SimpleNamespace(
        detector_mode="curve",
        detector_rows=np.int32(rows),
        detector_cols=np.int32(cols),
        detector_psize_u=np.float32(du_rad),
        detector_psize_w=np.float32(dw),
        col_coords=((np.arange(cols) - (cols - 1) / 2.0) * du_rad).astype(np.float32),
        row_coords=((np.arange(rows) - (rows - 1) / 2.0) * dw).astype(np.float32),
        cf1_col_coords=((np.arange(cols) - (cols - 1) / 2.0 + 0.5) * du_rad).astype(np.float32),
        cf1_row_coords=((np.arange(rows) - (rows - 1) / 2.0) * dw).astype(np.float32),
        sod=np.float32(sod),
        sdd=np.float32(sdd),
        delta_s=np.float32(delta_s),
        lambda_0=np.float32(0.25),
        source_pos=source_pos.astype(np.float32),
        gantry_begin_z=np.float32(turn * 0.25),
        gantry_movements=(turn * source_pos).astype(np.float32),
        pitch_per_turn_orig=np.float32(pitch),
        pitch_factor=np.float32(pitch / (rows * dw)),
        pitch_factor_calibrated=np.float32((pitch / (rows * dw)) * (sdd / sod)),
        cone_beam_angle=np.float32(math.atan((0.5 * rows * dw) / sdd)),
        total_projs=np.int32(views),
        angles_count=np.int32(views),
        projections_per_2pi=np.int32(1152),
        z_coord=np.linspace(-10.0, 10.0, 8, dtype=np.float32),
    )
    drho = 5.45
    sub = sub_helix_geometry(g, np.arange(1, views, 2), (0.0003331, -0.66, drho))
    assert float(sub.sod) == pytest.approx(sod + drho, abs=1e-4)
    assert float(sub.sdd) == pytest.approx(sdd + drho, abs=1e-4)
    assert float(sub.detector_psize_w) == pytest.approx(dw * (sdd + drho) / sdd, rel=1e-6)
    expected_w_nom = rows * dw * (sod + drho) / sdd
    assert float(sub.pitch_factor_calibrated) == pytest.approx(pitch / expected_w_nom, rel=1e-5)


@pytest.mark.parametrize("detector_mode", ["curve", "flat"])
def test_solver_grid_axial_envelope_unified_square_corner_bound(detector_mode: str):
    sod, sdd = 595.0, 1085.6
    cols, rows = 736, 64
    du_rad = 1.2858 / sdd
    dw = 1.0947
    if detector_mode == "curve":
        col_coords = (np.arange(cols, dtype=np.float64) - (cols - 1) / 2.0) * du_rad
        alpha_max = float(np.abs(col_coords).max()) + 0.5 * du_rad
    else:
        u_max = sdd * math.tan(0.5 * cols * du_rad)
        col_coords = np.linspace(-u_max, u_max, cols, dtype=np.float64)
        half_u = 0.5 * float(np.abs(np.diff(col_coords)).max())
        alpha_max = math.atan((float(np.abs(col_coords).max()) + half_u) / sdd)
    row_coords = (np.arange(rows, dtype=np.float64) - (rows - 1) / 2.0) * dw
    step = 1.0
    xy = (np.arange(16, dtype=np.float64) - 7.5) * step
    g = SimpleNamespace(
        sod=sod,
        sdd=sdd,
        detector_rows=rows,
        detector_cols=cols,
        col_coords=col_coords,
        row_coords=row_coords,
        gantry_movements=np.array([-20.0, 20.0], dtype=np.float64),
        gantry_begin_z=0.0,
        detector_mode=detector_mode,
        phantom_voxel_size_xy=step,
        phantom_voxel_size_z=step,
        x_coord=xy,
        y_coord=xy,
        z_coord=np.array([-5.0, 5.0], dtype=np.float64),
    )
    grid = solver_grid(g, padded=True)
    r_fov = sod * math.sin(alpha_max)
    x_half = 0.5 * grid.shape[2] * grid.step
    y_half = 0.5 * grid.shape[1] * grid.step
    r_pad = max(x_half, y_half, r_fov)
    r_corner = math.hypot(x_half, y_half)
    w_high = float(row_coords.max()) + 0.5 * dw

    # Exact supremum over all gantry angles lambda in [0, 2*pi) on the padded
    # square grid is achieved along the diagonal central ray (alpha = 0):
    # (sod + r_corner) / sdd >= sqrt((sod + r_pad)^2 + r_pad^2) / sdd.
    required_z_high = 20.0 + w_high * (sod + r_corner) / sdd
    required_z_low = -20.0 - w_high * (sod + r_corner) / sdd
    cardinal_corner_z_high = 20.0 + w_high * math.hypot(sod + r_pad, r_pad) / sdd
    circle_only_z_high = 20.0 + w_high * (sod + r_fov) / sdd

    grid_z_low = float(grid.z_start)
    grid_z_high = float(grid.z_start + grid.shape[0] * grid.step)
    assert grid_z_low <= required_z_low + 1e-6
    assert grid_z_high >= required_z_high - 1e-6
    assert required_z_high > cardinal_corner_z_high > circle_only_z_high
    # Must NOT diverge with 1/cos(alpha_max) on wide-fan curved detectors:
    assert grid_z_high - required_z_high < 2.0 * step


# ---------------------------------------------------------------------------
# Issue 6: DICOM orientation cosines, pixel-(0,0) center, 3-frame map, & mA
# ---------------------------------------------------------------------------


def test_dicom_orientation_patient_position_pixel_center_and_instance_isolation(tmp_path):
    dir_ffs = tmp_path / "ffs"
    dir_hfs = tmp_path / "hfs"
    dir_ffs.mkdir()
    dir_hfs.mkdir()
    ipp0 = (-188.5, -172.25, 120.0)
    _write_ct_image_slices(dir_ffs, patient_position="FFS", ipp0=ipp0, pixel_spacing=(0.75, 0.75))
    _write_ct_image_slices(dir_hfs, patient_position="HFS", ipp0=(-100.0, -100.0, 50.0))

    p_ffs = read_dicom_img_geometry(0, 3, str(dir_ffs))
    p_hfs = read_dicom_img_geometry(0, 3, str(dir_hfs))
    # Instance isolation: loading a second series must NOT overwrite the first parser!
    assert p_ffs.Patient_Position == "FFS"
    assert p_hfs.Patient_Position == "HFS"
    np.testing.assert_allclose(p_ffs.row_direction_cosines, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(p_ffs.col_direction_cosines, [0.0, 1.0, 0.0])
    np.testing.assert_allclose(p_ffs.slice_normal_cosines, [0.0, 0.0, 1.0])

    # Exact pixel-(0, 0) center alignment occurs at x_index_offset = y_index_offset = 0.0
    headers = [
        _make_ctpd_header(manufacturer="GENERIC", rotview=36, phi=-k * 2.0 * math.pi / 36, z_d=120.0 + k * 0.1)
        for k in range(37)
    ]
    proj_parser = extract_dicom_datahead_to_proj_parser(headers, verbose=False)
    geom_zero = build_geometry_dict(
        proj_parser,
        p_ffs,
        if_reverse_projection_order=False,
        calibration=GeometryCalibration(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    assert float(geom_zero["x_coord"][0]) == pytest.approx(ipp0[0], abs=1e-5)
    assert float(geom_zero["y_coord"][0]) == pytest.approx(ipp0[1], abs=1e-5)

    # Non-orthonormal direction cosines must be rejected
    dir_bad = tmp_path / "bad"
    dir_bad.mkdir()
    _write_ct_image_slices(dir_bad, iop=[1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="orthonormal"):
        read_dicom_img_geometry(0, 3, str(dir_bad))


def test_three_frame_spatial_inversion_and_tube_current_decoding():
    # 1. Verify (x, y, z) = (-x_D, -y_D, -z_D) under lambda = phi - pi/2 with zero 180-deg error
    r0 = 595.0
    phis = np.linspace(-2.0 * math.pi, 2.0 * math.pi, 73)
    x_d = -r0 * np.sin(phis)
    y_d = +r0 * np.cos(phis)
    lambdas = phis - 0.5 * math.pi
    x_alg = r0 * np.cos(lambdas)
    y_alg = r0 * np.sin(lambdas)
    np.testing.assert_allclose(x_alg, -x_d, atol=1e-12)
    np.testing.assert_allclose(y_alg, -y_d, atol=1e-12)

    # 2. Verify (0018,1151) XRayTubeCurrent and (7033,1065) PhotonStatistics decoding for PWLS
    ma_profile = np.array([200.0, 300.0, 400.0, 300.0], dtype=np.float32)
    headers_ma = [
        _make_ctpd_header(phi=-k * 0.1, z_d=float(k), tube_current_ma=float(ma))
        for k, ma in enumerate(ma_profile)
    ]
    parser_ma = extract_dicom_datahead_to_proj_parser(headers_ma, verbose=False)
    np.testing.assert_allclose(parser_ma.tube_current_ma, ma_profile, rtol=1e-6)

    headers_ps = [
        _make_ctpd_header(phi=-k * 0.1, z_d=float(k), photon_stats=np.full(16, float(ma) * 50.0, dtype=np.float32))
        for k, ma in enumerate(ma_profile)
    ]
    parser_ps = extract_dicom_datahead_to_proj_parser(headers_ps, verbose=False)
    sino = np.ones((4, 8, 16), dtype=np.float32)
    w_ma = compute_statistical_weights(sino, tube_current_ma=parser_ma.tube_current_ma)
    w_ps = compute_statistical_weights(sino, tube_current_ma=parser_ps.tube_current_ma)
    np.testing.assert_allclose(w_ma, w_ps, rtol=1e-6)
    assert float(w_ma[2, 0, 0] / w_ma[0, 0, 0]) == pytest.approx(2.0, rel=1e-5)


# ---------------------------------------------------------------------------
# Round-2 Medical Physics Audit Fixes (CB-SSRB FBP, Helical FDK, Orientation, Axial -1)
# ---------------------------------------------------------------------------


def _analytic_water_cylinder_curved_sinogram(
    *,
    angles_count: int,
    nu: int,
    nv: int,
    sod: float,
    sdd: float,
    alpha: np.ndarray,
    w_coords: np.ndarray,
    radius_mm: float = 160.0,
    mu_water: float = 0.0192,
) -> np.ndarray:
    """Exact 3D helical cone-beam line integrals of a z-invariant uniform water cylinder."""
    d_perp = sod * np.sin(alpha.astype(np.float64))
    chord_2d = 2.0 * mu_water * np.sqrt(np.maximum(radius_mm ** 2 - d_perp ** 2, 0.0))
    oblique = np.sqrt(sdd ** 2 + w_coords.astype(np.float64) ** 2) / sdd
    # Layout (angles, nv, nu) matches standard KatNet/FDK sinogram shape;
    # rebinning expects (angles, nu, nv), so callers transpose if needed.
    frame = (oblique[:, None] * chord_2d[None, :]).astype(np.float32)
    return np.broadcast_to(frame[None, :, :], (angles_count, nv, nu)).copy()


def test_curved_cb_ssrb_fbp_water_cylinder_native_zero_hu_and_no_radial_distortion(monkeypatch):
    sod, sdd = 595.0, 1085.6
    mu_water, r_cyl = 0.0192, 160.0
    angles_per_2pi, turns = 360, 3
    angles_count = angles_per_2pi * turns
    nu, nv = 361, 48
    alpha = np.linspace(-math.radians(24.0), math.radians(24.0), nu, dtype=np.float32)
    du = float(alpha[1] - alpha[0])
    dv = 1.5
    w_coords = ((np.arange(nv, dtype=np.float32) - (nv - 1) / 2.0) * dv).astype(np.float32)
    pitch = 32.0
    z_pos = (np.arange(angles_count, dtype=np.float32) / angles_per_2pi) * pitch
    z_target = np.array([48.0], dtype=np.float32)  # exact middle of 3-turn helix

    sino_vru = _analytic_water_cylinder_curved_sinogram(
        angles_count=angles_count, nu=nu, nv=nv, sod=sod, sdd=sdd,
        alpha=alpha, w_coords=w_coords, radius_mm=r_cyl, mu_water=mu_water,
    )
    # rebin_helical_to_fan_beam_torch takes (angles, nu, nv)
    sino_vur = np.transpose(sino_vru, (0, 2, 1)).copy()
    rebinned = rebin_helical_to_fan_beam_torch(
        proj_helic=sino_vur,
        angles_count=angles_count,
        angles_per_2pi=angles_per_2pi,
        nu=nu,
        nv=nv,
        dsd=sdd,
        dso=sod,
        du=du,
        dv=dv,
        dv_rebinned=1.0,
        pitch=pitch,
        z_pos=z_pos,
        z_resampled=z_target,
        u_coords=alpha,
        v_coords=w_coords,
        detector_mode="curve",
        device="cpu",
    )
    filtered = ramp_filter_curved_sinogram(
        rebinned,
        du,
        filter_name="ram-lak",
        fan_angles=alpha,
        z_chunk_size=1,
    )
    # Evaluate directly at isocenter (0, 0), mid-radius (80, 0), and 0.8*R_cyl (128, 0) & (0, -128)
    probe_x = np.array([0.0, 80.0, 128.0], dtype=np.float32)
    probe_y = np.array([-128.0, 0.0], dtype=np.float32)
    angles_2pi = np.linspace(0.0, 2.0 * math.pi, angles_per_2pi, endpoint=False, dtype=np.float32)
    recon = curved_fanbeam_backprojection_torch(
        filtered,
        angles=angles_2pi,
        fan_angles=alpha,
        x_coords=probe_x,
        y_coords=probe_y,
        sod=sod,
        z_chunk_size=1,
        device="cpu",
        backprojection_weight="distance_squared",
    )
    mu_center = float(recon[0, 1, 0])      # (x=0, y=0)
    mu_mid = float(recon[0, 1, 1])         # (x=80, y=0)
    mu_outer_x = float(recon[0, 1, 2])     # (x=128 = 0.8*R, y=0)
    mu_outer_y = float(recon[0, 0, 0])     # (x=0, y=-128 = -0.8*R)

    for label, val in (
        ("isocenter", mu_center),
        ("0.5*R", mu_mid),
        ("0.8*R_x", mu_outer_x),
        ("0.8*R_y", mu_outer_y),
    ):
        hu = 1000.0 * (val - mu_water) / mu_water
        assert abs(val - mu_water) / mu_water < 0.01, f"{label}: mu={val:.6f} ({hu:+.2f} HU)"
        assert abs(hu) < 10.0, f"{label}: native HU={hu:+.2f} exceeds +-10 HU"

    # CLI default must enable cosine_preweight and expose --no-cosine-preweight
    monkeypatch.setattr("sys.argv", ["prog", "--proj-folder", "p", "--img-folder", "i"])
    assert parse_curved_fbp_args().cosine_preweight is True
    monkeypatch.setattr("sys.argv", ["prog", "--proj-folder", "p", "--img-folder", "i", "--no-cosine-preweight"])
    assert parse_curved_fbp_args().cosine_preweight is False


def test_helical_fdk_water_cylinder_native_zero_hu_and_even_turn_window():
    sod, sdd = 595.0, 1085.6
    mu_water, r_cyl = 0.0192, 160.0
    views_per_turn, turns = 360, 3  # even views_per_turn exercises exact 360-view sliding window
    total_views = views_per_turn * turns
    # nv = 64, dv = 1.5 -> w_max = 47.25 mm > 0.5*pitch*sdd/(sod - 0.8*r_cyl) = 37.2 mm
    nu, nv = 361, 64
    alpha = np.linspace(-math.radians(24.0), math.radians(24.0), nu, dtype=np.float32)
    dv = 1.5
    w_coords = ((np.arange(nv, dtype=np.float32) - (nv - 1) / 2.0) * dv).astype(np.float32)
    delta_s = float(2.0 * math.pi / views_per_turn)
    pitch = 32.0
    source_pos = (np.arange(total_views, dtype=np.float32) * delta_s)
    gantry_movements = (np.arange(total_views, dtype=np.float32) / views_per_turn) * pitch

    sino = _analytic_water_cylinder_curved_sinogram(
        angles_count=total_views, nu=nu, nv=nv, sod=sod, sdd=sdd,
        alpha=alpha, w_coords=w_coords, radius_mm=r_cyl, mu_water=mu_water,
    )
    geom = SimpleNamespace(
        detector_mode="curve",
        detector_rows=nv,
        detector_cols=nu,
        col_coords=alpha,
        row_coords=w_coords,
        sod=sod,
        sdd=sdd,
        lambda_0=0.0,
        delta_s=delta_s,
        projections_per_2pi=views_per_turn,
        source_pos=source_pos,
        gantry_begin_z=0.0,
        gantry_movements=gantry_movements,
        x_coord=np.array([0.0, 80.0, 128.0], dtype=np.float32),
        y_coord=np.array([-128.0, 0.0], dtype=np.float32),
        z_coord=np.array([48.0], dtype=np.float32),
    )
    filtered_cpu, u_flat, v_flat = filter_all_projections(
        sino, geom, device=torch.device("cpu"), dtype=torch.float32,
        filter_name="ram-lak", view_chunk_size=128,
    )
    recon = backproject_helical_fdk(
        filtered_cpu, u_flat, v_flat, geom,
        device=torch.device("cpu"), dtype=torch.float32,
        z_chunk_size=1, view_chunk_size=128,
    ).numpy()
    for label, val in (
        ("isocenter", float(recon[0, 1, 0])),
        ("0.5*R", float(recon[0, 1, 1])),
        ("0.8*R_x", float(recon[0, 1, 2])),
        ("0.8*R_y", float(recon[0, 0, 0])),
    ):
        hu = 1000.0 * (val - mu_water) / mu_water
        assert abs(val - mu_water) / mu_water < 0.01, f"Helical FDK {label}: mu={val:.6f} ({hu:+.2f} HU)"
        assert abs(hu) < 10.0, f"Helical FDK {label}: native HU={hu:+.2f} exceeds +-10 HU"

    # Also verify circular (pitch = 0, single 360-view turn) does not clip half the turn!
    geom_circ = SimpleNamespace(**vars(geom))
    geom_circ.source_pos = source_pos[:views_per_turn]
    geom_circ.gantry_movements = np.zeros(views_per_turn, dtype=np.float32)
    geom_circ.z_coord = np.array([0.0], dtype=np.float32)
    recon_circ = backproject_helical_fdk(
        filtered_cpu[:views_per_turn], u_flat, v_flat, geom_circ,
        device=torch.device("cpu"), dtype=torch.float32,
        z_chunk_size=1, view_chunk_size=128,
    ).numpy()
    mu_circ = float(recon_circ[0, 1, 0])
    assert abs(mu_circ - mu_water) / mu_water < 0.01, f"Circular FDK isocenter mu={mu_circ:.6f}"


@pytest.mark.parametrize("manufacturer, model", [
    ("SIEMENS", "Somatom Definition Flash"),
    ("GE", "Discovery CT750 HD"),
])
@pytest.mark.parametrize("patient_position", ["FFS", "HFS"])
@pytest.mark.parametrize("dz_d_per_turn", [+34.435, -34.435])  # P > 0 (foot-to-head) vs P < 0 (head-to-foot)
@pytest.mark.parametrize("slice_dz", [-1.5, +1.5])  # Sup->Inf vs reversed Inf->Sup slice export
def test_orientation_and_slice_order_decoupled_from_pitch_sign(
    tmp_path,
    manufacturer: str,
    model: str,
    patient_position: str,
    dz_d_per_turn: float,
    slice_dz: float,
):
    rotview = 36
    n_views = 73
    step_phi = -2.0 * math.pi / rotview  # CW gantry -> pitch has same sign as dz_d_per_turn
    phis = np.remainder(0.4 + np.arange(n_views, dtype=np.float64) * step_phi, 2.0 * math.pi)
    z_d = 100.0 + (np.arange(n_views, dtype=np.float64) / rotview) * dz_d_per_turn
    headers = [
        _make_ctpd_header(manufacturer=manufacturer, rotview=rotview, phi=float(p), z_d=float(z))
        for p, z in zip(phis, z_d)
    ]
    proj_parser = extract_dicom_datahead_to_proj_parser(headers, verbose=False)

    img_dir = tmp_path / f"{manufacturer}_{patient_position}_{dz_d_per_turn:+.0f}_{slice_dz:+.1f}"
    img_dir.mkdir()
    _write_ct_image_slices(img_dir, patient_position=patient_position, ipp0=(-180.0, -180.0, 200.0), dz=slice_dz, n_slices=5)
    img_parser = read_dicom_img_geometry(0, 5, str(img_dir))
    img_parser.Manufacturer = manufacturer
    img_parser.ManufacturerModelName = model

    geom = build_geometry_dict(
        proj_parser,
        img_parser,
        if_reverse_projection_order=False,
        calibration=GeometryCalibration(0.0, 0.0, 0.0, 0.0, 0.0),
    )

    if manufacturer == "SIEMENS":
        expected_sz = -1.0 if patient_position == "FFS" else +1.0
        expected_flip_x = (patient_position == "HFS")
    else:
        expected_sz = +1.0
        expected_flip_x = False

    expected_world_dz = -expected_sz * slice_dz
    assert geom["flip_x_direction"] is expected_flip_x
    assert float(geom["phantom_voxel_size_z"]) == pytest.approx(expected_world_dz, abs=1e-5)
    assert geom["flip_z_direction"] is (expected_world_dz < 0.0)
    # Consecutive slices in z_coord must step by exact expected_world_dz regardless of sign(P)!
    np.testing.assert_allclose(np.diff(geom["z_coord"]), expected_world_dz, atol=1e-4)

    # Reversed ImageOrientationPatient row cosine [-1, 0, 0, 0, 1, 0] must toggle flip_x_direction via XOR
    img_dir_revx = tmp_path / f"revx_{manufacturer}_{patient_position}_{dz_d_per_turn:+.0f}_{slice_dz:+.1f}"
    img_dir_revx.mkdir()
    _write_ct_image_slices(
        img_dir_revx,
        patient_position=patient_position,
        iop=[-1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ipp0=(+180.0, -180.0, 200.0),
        dz=slice_dz,
        n_slices=5,
    )
    img_revx = read_dicom_img_geometry(0, 5, str(img_dir_revx))
    img_revx.Manufacturer = manufacturer
    img_revx.ManufacturerModelName = model
    geom_revx = build_geometry_dict(
        proj_parser,
        img_revx,
        if_reverse_projection_order=False,
        calibration=GeometryCalibration(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    assert geom_revx["flip_x_direction"] is (not expected_flip_x)


def test_axial_grid_zero_offset_exact_alignment_and_mayo_calibration_invariance(tmp_path):
    # 1. Neutral calibration and generic default card must use exact (0, 0, 0) index offsets
    assert (NEUTRAL_CALIBRATION.x_index_offset, NEUTRAL_CALIBRATION.y_index_offset, NEUTRAL_CALIBRATION.z_index_offset) == (0.0, 0.0, 0.0)
    default_cal = select_scanner_card("GENERIC", "Unknown").load_calibration()
    assert (default_cal.x_index_offset, default_cal.y_index_offset, default_cal.z_index_offset) == (0.0, 0.0, 0.0)

    # 2. Verify delta_z = 0 aligns slice 0 with z_ipp[0] AND slice N-1 with z_ipp[-1]
    #    for both reverse_projection_order in {False, True} and both slice_dz in {-1.5, +1.5}!
    rotview, n_views = 36, 73
    phis = np.remainder(0.5 - np.arange(n_views, dtype=np.float64) * (2.0 * math.pi / rotview), 2.0 * math.pi)
    z_d = 150.0 + (np.arange(n_views, dtype=np.float64) / rotview) * 30.0
    proj_generic = extract_dicom_datahead_to_proj_parser(
        [_make_ctpd_header(manufacturer="GENERIC", rotview=rotview, phi=float(p), z_d=float(z)) for p, z in zip(phis, z_d)],
        verbose=False,
    )
    for slice_dz in (-1.5, +1.5):
        img_dir = tmp_path / f"align_{slice_dz:+.1f}"
        img_dir.mkdir()
        n_slices = 6
        z0_lps = 180.0
        _write_ct_image_slices(img_dir, patient_position="FFS", ipp0=(-150.0, -150.0, z0_lps), dz=slice_dz, n_slices=n_slices)
        img_parser = read_dicom_img_geometry(0, n_slices, str(img_dir))
        z_lps = z0_lps + np.arange(n_slices, dtype=np.float64) * slice_dz
        for rev in (False, True):
            geom = build_geometry_dict(
                proj_generic,
                img_parser,
                if_reverse_projection_order=rev,
                calibration=GeometryCalibration(0.0, 0.0, 0.0, 0.0, 0.0),
            )
            z_src_ref = float(z_d[-1] if rev else z_d[0])
            expected_z_world = float(geom["gantry_begin_z"]) + (z_src_ref - z_lps)
            np.testing.assert_allclose(geom["z_coord"], expected_z_world, atol=1e-4)

    # 3. Verify EXACT 0.000000 mm physical coordinate invariance on all 3 Mayo archetypes
    #    comparing new code + shifted CSVs against pre-fix formula + pre-fix CSV offsets!
    archetypes = [
        # (name, manufacturer, model, patient_pos, dz_d_per_turn, slice_dz, legacy_z_offset, expected_new_z_offset)
        ("GE_C001", "GE", "Discovery CT750 HD", "FFS", -39.454, -1.25, 1.23, -0.77),
        ("Siemens_C002", "SIEMENS", "Somatom Definition Flash", "FFS", +34.435, -1.50, 1.70, -0.30),
        ("Siemens_C095", "SIEMENS", "Somatom Definition Flash", "HFS", -34.435, -1.50, 1.70, -0.30),
    ]
    for name, mfr, model, ppos, dz_d_turn, slice_dz, legacy_z_off, new_z_off in archetypes:
        card = select_scanner_card(mfr, model)
        cal = card.load_calibration()
        assert cal.z_index_offset == pytest.approx(new_z_off, abs=1e-9), name

        z_d_case = 120.0 + (np.arange(n_views, dtype=np.float64) / rotview) * dz_d_turn
        proj_case = extract_dicom_datahead_to_proj_parser(
            [_make_ctpd_header(manufacturer=mfr, rotview=rotview, phi=float(p), z_d=float(z)) for p, z in zip(phis, z_d_case)],
            verbose=False,
        )
        img_dir = tmp_path / name
        img_dir.mkdir()
        n_slices = 8
        z0_lps = 210.0
        _write_ct_image_slices(img_dir, patient_position=ppos, ipp0=(-180.0, -180.0, z0_lps), dz=slice_dz, n_slices=n_slices)
        img_case = read_dicom_img_geometry(0, n_slices, str(img_dir))
        img_case.Manufacturer = mfr
        img_case.ManufacturerModelName = model

        s_z = -1.0 if (mfr == "SIEMENS" and ppos == "FFS") else +1.0
        legacy_first_z = s_z * z0_lps
        legacy_last_z = s_z * (z0_lps + (n_slices - 1) * slice_dz)
        legacy_dz = abs(slice_dz) if proj_case.pitch < 0 else -abs(slice_dz)

        for rev in (False, True):
            geom_new = build_geometry_dict(proj_case, img_case, if_reverse_projection_order=rev)
            if rev:
                legacy_z_center = (z_d_case[-1] - legacy_last_z) - legacy_dz * (n_slices / 2.0)
            else:
                legacy_z_center = (z_d_case[0] - legacy_first_z) + legacy_dz * (n_slices / 2.0 - 1.0)
            legacy_z_coord = (
                (np.arange(n_slices, dtype=np.float32) - (n_slices - legacy_z_off) / 2.0) * legacy_dz
                + legacy_z_center
                + float(geom_new["gantry_begin_z"])
            )
            np.testing.assert_allclose(geom_new["z_coord"], legacy_z_coord, atol=1e-4)
