"""Pure-NumPy contract tests for dicom_ct_pd readers, scanner cards, FFS, and vector geometry."""

from __future__ import annotations

import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
import pytest

from dicom_ct_pd import (
    VectorGeometry,
    build_geometry_dict,
    build_vector_geometry,
    check_alternating_offsets,
    check_uniform_helix,
    compute_signed_helical_pitch,
    extract_dicom_datahead_to_proj_parser,
    physical_coordinates_np,
    read_dicom,
    read_dicom_img,
    read_dicom_img_geometry,
    read_proj_headers,
    read_proj_slice,
    reconstruction_radius,
    reconstruction_voxel_spacing_mm,
    resampling_indices_np,
    select_scanner_card,
    shifted_source_np,
    solver_grid,
    sub_helix_geometry,
    view_offsets,
)
from dicom_ct_pd.ffs_geometry import FocalSpotGeometryError
from dicom_ct_pd.scanner_cards.calibration import GeometryCalibration

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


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
) -> Dataset:
    ds = Dataset()
    ds.Manufacturer = manufacturer
    ds.Rows = int(rows_nu)
    ds.Columns = int(cols_nv)
    ds.RescaleSlope = 0.001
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
    return ds


def _write_ctpd_proj_series(
    folder: Path,
    *,
    manufacturer: str = "SIEMENS",
    rotview: int = 36,
    n_views: int = 72,
    dphi_sign: float = -1.0,
    dz_d_per_turn: float = 34.435,
    nu: int = 16,
    nv: int = 8,
    alternating_ffs: bool = False,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for k in range(n_views):
        path = folder / f"proj_{k:04d}.dcm"
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
        ds.SOPClassUID = meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        phi = float((0.3 + k * dphi_sign * 2.0 * math.pi / rotview) % (2.0 * math.pi))
        z_d = float(100.0 + (k / rotview) * dz_d_per_turn)
        hdr = _make_ctpd_header(
            manufacturer=manufacturer,
            rows_nu=nu,
            cols_nv=nv,
            rotview=rotview,
            phi=phi,
            z_d=z_d,
            ffs_mode="FFSZ" if alternating_ffs else "NONE",
            dphi=0.0003331 if (alternating_ffs and k % 2) else 0.0,
            dz=-0.66 if (alternating_ffs and k % 2) else 0.0,
            drho=5.45 if (alternating_ffs and k % 2) else 0.0,
        )
        for elem in hdr:
            ds.add(elem)
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
        ds.PixelRepresentation = 0
        ds.PixelData = np.full((nv, nu), 500 + k, dtype="<u2").tobytes()
        pydicom.dcmwrite(str(path), ds)


def _write_ct_image_series(
    folder: Path,
    *,
    manufacturer: str = "SIEMENS",
    model: str = "Somatom Definition Flash",
    patient_position: str = "FFS",
    iop: list[float] | None = None,
    ipp0: tuple[float, float, float] = (-180.0, -180.0, 200.0),
    dz: float = -1.5,
    n_slices: int = 5,
    rows: int = 8,
    cols: int = 8,
    pixel_spacing: tuple[float, float] = (0.75, 0.75),
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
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
        ds.Manufacturer = manufacturer
        ds.ManufacturerModelName = model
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
        ds.PixelData = np.full(rows * cols, 1024 + s, dtype="<i2").tobytes()
        pydicom.dcmwrite(str(path), ds)


def test_dicom_projection_and_image_roundtrip(tmp_path):
    proj_dir = tmp_path / "proj"
    img_dir = tmp_path / "img"
    _write_ctpd_proj_series(proj_dir, rotview=18, n_views=36, alternating_ffs=True)
    _write_ct_image_series(img_dir, n_slices=4)

    sino, proj_parser = read_dicom(0, 36, str(proj_dir), verbose=False)
    assert sino.shape == (36, 8, 16)
    np.testing.assert_allclose(sino[0], 0.5, atol=1e-6)
    np.testing.assert_allclose(read_proj_slice(str(proj_dir), slice(0, 5)), sino[:5], rtol=1e-6, atol=1e-6)

    hdr_parser = read_proj_headers(0, 36, str(proj_dir))
    assert hdr_parser.pitch == pytest.approx(proj_parser.pitch, rel=1e-6)

    imgs, img_parser = read_dicom_img(0, 4, str(img_dir))
    img_geom_only = read_dicom_img_geometry(0, 4, str(img_dir))
    assert imgs.shape == (4, 8, 8)
    np.testing.assert_allclose(imgs[0], 0.0, atol=1e-6)
    assert img_geom_only.Patient_Position == "FFS"
    assert img_geom_only.Z_Pixel_Spacing == pytest.approx(-1.5)

    geom = build_geometry_dict(proj_parser, img_parser, if_reverse_projection_order=True)
    assert geom["scanner"] == "Siemens Somatom Definition Flash"
    assert geom["flip_x_direction"] is False
    assert geom["flip_z_direction"] is True
    assert geom["calibration"].z_index_offset == pytest.approx(-0.30)


@pytest.mark.parametrize(
    "dphi_sign, dz_d_per_turn, expected",
    [
        (-1.0, +34.435, +34.435),
        (-1.0, -39.454, -39.454),
        (+1.0, -34.435, +34.435),
        (+1.0, +39.454, -39.454),
    ],
)
def test_cw_ccw_signed_pitch_and_reversal_invariance(dphi_sign: float, dz_d_per_turn: float, expected: float):
    rotview, n_views = 36, 73
    phis = np.remainder(0.6 + np.arange(n_views) * dphi_sign * (2.0 * math.pi / rotview), 2.0 * math.pi)
    z_d = 10.0 + (np.arange(n_views) / rotview) * dz_d_per_turn
    assert compute_signed_helical_pitch(phis, z_d) == pytest.approx(expected, rel=1e-5)
    assert compute_signed_helical_pitch(phis[::-1], z_d[::-1]) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("patient_position, expected_flip_x, expected_sz", [
    ("FFS", False, -1.0),
    ("HFS", True, +1.0),
])
@pytest.mark.parametrize("dz_d_per_turn", [+34.435, -34.435])
@pytest.mark.parametrize("slice_dz", [-1.5, +1.5])
def test_patient_position_iop_and_slice_order(
    tmp_path, patient_position: str, expected_flip_x: bool, expected_sz: float, dz_d_per_turn: float, slice_dz: float
):
    rotview, n_views = 36, 73
    phis = np.remainder(0.2 - np.arange(n_views) * (2.0 * math.pi / rotview), 2.0 * math.pi)
    z_d = 50.0 + (np.arange(n_views) / rotview) * dz_d_per_turn
    proj = extract_dicom_datahead_to_proj_parser(
        [_make_ctpd_header(manufacturer="SIEMENS", rotview=rotview, phi=float(p), z_d=float(z)) for p, z in zip(phis, z_d)],
        verbose=False,
    )
    img_dir = tmp_path / f"{patient_position}_{dz_d_per_turn:+.0f}_{slice_dz:+.1f}"
    _write_ct_image_series(img_dir, patient_position=patient_position, dz=slice_dz, n_slices=4)
    img = read_dicom_img_geometry(0, 4, str(img_dir))
    g = build_geometry_dict(proj, img, if_reverse_projection_order=False, calibration=GeometryCalibration())
    assert g["flip_x_direction"] is expected_flip_x
    assert float(g["phantom_voxel_size_z"]) == pytest.approx(-expected_sz * slice_dz, abs=1e-5)
    assert g["flip_z_direction"] is ((-expected_sz * slice_dz) < 0.0)

    # Reversed IOP row cosine toggles flip_x_direction via XOR
    img_dir_rev = tmp_path / f"rev_{patient_position}_{dz_d_per_turn:+.0f}_{slice_dz:+.1f}"
    _write_ct_image_series(
        img_dir_rev,
        patient_position=patient_position,
        iop=[-1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ipp0=(+180.0, -180.0, 200.0),
        dz=slice_dz,
        n_slices=4,
    )
    g_rev = build_geometry_dict(
        proj, read_dicom_img_geometry(0, 4, str(img_dir_rev)),
        if_reverse_projection_order=False, calibration=GeometryCalibration(),
    )
    assert g_rev["flip_x_direction"] is (not expected_flip_x)


@pytest.mark.parametrize("env_var", ["DICOM_CT_PD_SCANNER_CARD_PLUGINS", "KATNET_SCANNER_CARD_PLUGINS"])
def test_scanner_card_plugin_env_vars(tmp_path, env_var: str):
    plugin_file = tmp_path / "custom_card.py"
    plugin_file.write_text(
        """
from dicom_ct_pd.scanner_cards import DefaultDicomCtPdCard, register_scanner_card

class CustomTestCard(DefaultDicomCtPdCard):
    card_id = "custom_test_scanner"
    scanner_name = "Custom Test CT"
    manufacturers = ("CUSTOM_VENDOR",)
    model_aliases = ("Model X",)

register_scanner_card(CustomTestCard())
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.pop("DICOM_CT_PD_SCANNER_CARD_PLUGINS", None)
    env.pop("KATNET_SCANNER_CARD_PLUGINS", None)
    env["PYTHONPATH"] = str(SRC_DIR)
    env[env_var] = str(plugin_file)

    script = """
from dicom_ct_pd import select_scanner_card
card = select_scanner_card("CUSTOM_VENDOR", "Model X")
assert card.card_id == "custom_test_scanner"
print("PLUGIN_OK", card.card_id)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PLUGIN_OK custom_test_scanner" in proc.stdout


def _sample_geometry(detector_mode: str = "curve") -> dict:
    sod, sdd = 595.0, 1085.6
    cols, rows = 48, 8
    if detector_mode == "curve":
        col_coords = ((np.arange(cols) - (cols - 1) / 2.0) * 0.014).astype(np.float64)
        psize_u = 0.014
    else:
        col_coords = ((np.arange(cols) - (cols - 1) / 2.0) * 15.0).astype(np.float64)
        psize_u = 15.0
    row_coords = ((np.arange(rows) - (rows - 1) / 2.0) * 10.0).astype(np.float64)
    n_views = 48
    return {
        "sod": sod,
        "sdd": sdd,
        "detector_mode": detector_mode,
        "detector_rows": rows,
        "detector_cols": cols,
        "detector_psize_u": psize_u,
        "detector_psize_w": 10.0,
        "col_coords": col_coords,
        "row_coords": row_coords,
        "cf1_col_coords": col_coords + 0.5 * psize_u,
        "cf1_row_coords": row_coords,
        "source_pos": np.linspace(0.0, 4.0 * math.pi, n_views, endpoint=False),
        "lambda_0": 0.25,
        "delta_s": 4.0 * math.pi / n_views,
        "pitch_per_turn_orig": 34.435,
        "gantry_begin_z": 0.25 * 34.435 / (2.0 * math.pi),
        "gantry_movements": np.linspace(0.0, 68.87, n_views, endpoint=False),
        "total_projs": n_views,
        "angles_count": n_views,
        "projections_per_2pi": n_views // 2,
        "ffs_reverse_views": False,
        "phantom_voxel_size_xy": 20.0,
        "phantom_voxel_size_z": 20.0,
        "x_coord": (np.arange(6) - 2.5) * 20.0,
        "y_coord": (np.arange(6) - 2.5) * 20.0,
        "z_coord": (np.arange(6) - 2.5) * 20.0,
    }


def test_vector_geometry_orthogonality_ffs_and_exporters():
    g_curve = _sample_geometry("curve")
    n_views = g_curve["angles_count"]
    parser = SimpleNamespace(
        du=0.014 * g_curve["sdd"],
        dv=10.0,
        dangles=np.linspace(-0.0005, 0.0005, n_views),
        dz=np.linspace(-0.4, 0.4, n_views),
        drho=np.linspace(-0.2, 0.2, n_views),
    )

    grid = solver_grid(g_curve, padded=True)
    assert reconstruction_voxel_spacing_mm(g_curve) == (20.0, 20.0, 20.0)
    assert all(p >= 0 for pair in grid.padding_zyx for p in pair)

    vg_nom = build_vector_geometry(g_curve, parser, volume_center=grid.center, apply_ffs=False)
    vg_ffs = build_vector_geometry(g_curve, parser, volume_center=grid.center, apply_ffs=True)
    assert isinstance(vg_ffs, VectorGeometry)
    assert vg_nom.ffs_applied is False
    assert vg_ffs.ffs_applied is True
    assert vg_nom.bend_sign == pytest.approx(1.0)
    assert vg_nom.detector_shape == (48, 8)
    assert vg_nom.detector_spacing == pytest.approx((0.014 * 1085.6, 10.0))

    # Unit orthogonality and exact SDD distance on nominal frame
    np.testing.assert_allclose(np.linalg.norm(vg_nom.u_axis, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(vg_nom.v_axis, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.sum(vg_nom.u_axis * vg_nom.v_axis, axis=1), 0.0, atol=1e-12)
    ray = vg_nom.detector - vg_nom.source
    np.testing.assert_allclose(np.linalg.norm(ray, axis=1), g_curve["sdd"], atol=1e-10)
    np.testing.assert_allclose(np.sum(vg_nom.u_axis * ray, axis=1), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.sum(vg_nom.v_axis * ray, axis=1), 0.0, atol=1e-10)

    # FFS moves ONLY the source with negated DICOM dz; detector frame is stationary
    np.testing.assert_array_equal(vg_ffs.detector, vg_nom.detector)
    np.testing.assert_array_equal(vg_ffs.u_axis, vg_nom.u_axis)
    np.testing.assert_array_equal(vg_ffs.v_axis, vg_nom.v_axis)
    angles = g_curve["source_pos"] + g_curve["lambda_0"]
    z_shift = g_curve["gantry_movements"] + g_curve["gantry_begin_z"]
    expected_src = shifted_source_np(
        g_curve["sod"], angles, z_shift, parser.dangles, -parser.dz, parser.drho
    ) - grid.center
    np.testing.assert_allclose(vg_ffs.source, expected_src, atol=1e-12)

    # Exporters: diffct arrays, ASTRA cone_vec (warns on curve), TIGRE params
    src32, det32, u32, v32 = vg_ffs.to_diffct_arrays()
    for arr in (src32, det32, u32, v32):
        assert arr.shape == (n_views, 3) and arr.dtype == np.float32

    with pytest.warns(UserWarning, match="ASTRA cone_vec assumes a flat detector"):
        cone_vec = vg_ffs.to_astra_cone_vec(voxel_size=2.0)
    assert cone_vec.shape == (n_views, 12)
    np.testing.assert_allclose(cone_vec[:, 0:3], vg_ffs.source / 2.0, atol=1e-12)
    np.testing.assert_allclose(cone_vec[:, 3:6], vg_ffs.detector / 2.0, atol=1e-12)
    np.testing.assert_allclose(cone_vec[:, 6:9], vg_ffs.u_axis * (vg_ffs.detector_spacing[0] / 2.0), atol=1e-12)
    np.testing.assert_allclose(cone_vec[:, 9:12], vg_ffs.v_axis * (vg_ffs.detector_spacing[1] / 2.0), atol=1e-12)

    with pytest.warns(UserWarning, match="TIGRE geometry export approximation"):
        tigre = vg_ffs.to_tigre_params()
    assert tigre["DSD"] == pytest.approx(1085.6)
    assert tigre["DSO"] == pytest.approx(595.0)
    assert tigre["mode"] == "cone"
    np.testing.assert_array_equal(tigre["nDetector"], np.array([8, 48]))
    np.testing.assert_allclose(tigre["dDetector"], np.array([10.0, 0.014 * 1085.6]))
    assert tigre["offOrigin"].shape == (n_views, 3)

    # Flat detector without FFS emits zero warnings on ASTRA and TIGRE exporters
    g_flat = _sample_geometry("flat")
    vg_flat = build_vector_geometry(g_flat, apply_ffs=False)
    assert vg_flat.detector_spacing == pytest.approx((15.0, 10.0))
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cv_flat = vg_flat.to_astra_cone_vec(voxel_size=1.0)
        tp_flat = vg_flat.to_tigre_params()
    assert not caught
    assert cv_flat.shape == (n_views, 12)
    assert tp_flat["detector_mode"] == "flat"


def test_ffs_geometry_ray_cylinder_intersection_and_sub_helix():
    g = _sample_geometry("curve")
    offset = (0.0003331, -0.66, 5.45)
    dphi, dz, drho = offset
    sod, sdd = g["sod"], g["sdd"]

    # Zero offset is exact identity
    col_id, row_id = resampling_indices_np(g, (0.0, 0.0, 0.0))
    np.testing.assert_allclose(col_id[0], np.arange(g["detector_cols"]), atol=1e-12)
    np.testing.assert_allclose(row_id[:, 0], np.arange(g["detector_rows"]), atol=1e-12)

    # Exact 3-D ray-cylinder intersection geometry check for non-zero (dphi, dz, drho)
    beta_v = np.linspace(-0.3, 0.3, 13)
    w_v = np.linspace(-30.0, 30.0, 7)
    alpha_p, w_p = physical_coordinates_np(g, offset, beta_v[None, :], w_v[:, None])

    # Hit point on physical cylinder of radius sdd centered at nominal focus (sod, 0, 0)
    hit_x = sod - sdd * np.cos(alpha_p)
    hit_y = sdd * np.sin(alpha_p)
    hit_z = w_p
    np.testing.assert_allclose(np.hypot(hit_x - sod, hit_y), sdd, atol=1e-11)

    # Vector from shifted source to hit point must be positively collinear with virtual ray
    s_x = (sod + drho) * math.cos(dphi)
    s_y = (sod + drho) * math.sin(dphi)
    s_z = -dz
    d_x = -(sdd + drho) * np.cos(beta_v[None, :] - dphi)
    d_y = (sdd + drho) * np.sin(beta_v[None, :] - dphi)
    d_z = w_v[:, None]
    t_x = (hit_x - s_x) / d_x
    np.testing.assert_allclose(hit_y - s_y, t_x * d_y, atol=1e-10)
    np.testing.assert_allclose(hit_z - s_z, t_x * d_z, atol=1e-10)
    assert np.all(t_x > 0.0)

    # Validation helpers & sub_helix_geometry
    n_views = g["angles_count"]
    parser = SimpleNamespace(
        dangles=np.full(n_views, dphi),
        dz=np.where(np.arange(n_views) % 2 == 1, dz, 0.0),
        drho=np.where(np.arange(n_views) % 2 == 1, drho, 0.0),
    )
    offsets = view_offsets(parser, n_views)
    check_alternating_offsets(offsets)
    check_uniform_helix(g["source_pos"], g["gantry_movements"])
    with pytest.raises(FocalSpotGeometryError):
        check_alternating_offsets(np.zeros((n_views, 3)))

    sub = sub_helix_geometry(g, np.arange(1, n_views, 2), offset)
    assert float(sub.sod) == pytest.approx(sod + drho, abs=1e-4)
    assert float(sub.sdd) == pytest.approx(sdd + drho, abs=1e-4)
    assert reconstruction_radius(g) > 0.0
