"""Known-answer tests for the helical WFBP baseline (KatNet/baseline/recon_wfbp.py)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from KatNet.baseline.recon_wfbp import ascending_view_order, reconstruct_stierstorfer_wfbp

MU = 0.02      # water-like attenuation, 1/mm
RADIUS = 100.0  # mm, infinite cylinder along z, centred on the rotation axis


def _scan(descending: bool = False):
    """Small helical scan of an infinite centred cylinder with analytic line integrals."""
    sod, sdd = 500.0, 900.0
    views_per_turn, turns, rows, cols = 128, 3, 16, 96
    du, dw = 0.008, 1.0
    pitch = 8.0
    n_views = views_per_turn * turns
    delta_s = 2.0 * math.pi / views_per_turn
    col = du * (np.arange(cols) - (cols - 1) / 2)
    row = dw * (np.arange(rows) - (rows - 1) / 2)
    steps = np.arange(n_views, dtype=np.float64)
    if descending:  # clockwise: angles fall while the table still advances
        source_pos, pitch, delta_s = -delta_s * steps, -pitch, -delta_s
    else:
        source_pos = delta_s * steps
    gantry = abs(pitch) * steps / views_per_turn
    d = sod * np.sin(col)
    chord = 2.0 * np.sqrt(np.clip(RADIUS ** 2 - d ** 2, 0.0, None))
    stretch = np.sqrt(sdd ** 2 + row ** 2) / sdd
    sinogram = np.broadcast_to((MU * stretch[:, None] * chord[None, :]).astype(np.float32),
                               (n_views, rows, cols)).copy()
    xy = np.linspace(-120.0, 120.0, 32)
    geometry = SimpleNamespace(
        projections_per_2pi=views_per_turn, sod=sod, sdd=sdd, pitch_per_turn_orig=pitch,
        delta_s=delta_s, lambda_0=0.0, gantry_begin_z=0.0, source_pos=source_pos,
        gantry_movements=gantry, col_coords=col, row_coords=row, detector_psize_u=du,
        detector_psize_w=dw, x_coord=xy, y_coord=xy, z_coord=np.array([10.0, 12.0, 14.0]),
    )
    return sinogram, geometry


def _radius_masks(geometry):
    yy, xx = np.meshgrid(geometry.y_coord, geometry.x_coord, indexing="ij")
    r = np.hypot(xx, yy)
    return r < 60.0, (r > 112.0) & (r < 150.0)


def test_cylinder_attenuation_is_recovered():
    sinogram, geometry = _scan()
    volume, missing = reconstruct_stierstorfer_wfbp(sinogram, geometry, window="none", z_chunk_size=4)
    inside, outside = _radius_masks(geometry)
    assert volume.shape == (3, 32, 32)
    assert np.isfinite(volume).all()
    assert volume[:, inside].mean() == pytest.approx(MU, rel=0.03)
    assert abs(volume[:, outside].mean()) < 0.05 * MU
    assert missing == 0.0


def test_descending_angles_are_rejected_by_the_core():
    sinogram, geometry = _scan(descending=True)
    with pytest.raises(ValueError, match="ascending"):
        reconstruct_stierstorfer_wfbp(sinogram, geometry)


def test_descending_scan_matches_after_reordering():
    sinogram, geometry = _scan(descending=True)
    ordered_sino, ordered_geometry = ascending_view_order(sinogram, geometry)
    assert np.all(np.diff(ordered_geometry.source_pos) > 0)
    assert ordered_geometry.gantry_movements[0] == geometry.gantry_movements[-1]
    volume, _ = reconstruct_stierstorfer_wfbp(ordered_sino, ordered_geometry, window="none", z_chunk_size=4)
    inside, _ = _radius_masks(geometry)
    assert volume[:, inside].mean() == pytest.approx(MU, rel=0.03)


def test_ascending_scan_is_left_alone():
    sinogram, geometry = _scan()
    same_sino, same_geometry = ascending_view_order(sinogram, geometry)
    assert same_sino is sinogram and same_geometry is geometry


@pytest.mark.parametrize("window", ["none", "ram-lak", "shepp-logan", "hann", "cosine"])
def test_window_report_matches_the_filter(window):
    from KatNet.baseline.filter_window_report import window_samples
    from KatNet.baseline.recon_wfbp import _ramp_filter_1d
    geometry = SimpleNamespace(detector_cols=96)
    u, gain, length = window_samples("wfbp", window, geometry, SimpleNamespace())
    response, n_fft = _ramp_filter_1d(96, 1.0, window=window)
    ramp, _ = _ramp_filter_1d(96, 1.0, window="none")
    assert length == n_fft
    nonzero = ramp.numpy() > 1e-6
    np.testing.assert_allclose(gain[nonzero], (response.numpy() / ramp.numpy())[nonzero], rtol=1e-4, atol=1e-6)


def test_batch_runs_wfbp_end_to_end(tmp_path, monkeypatch):
    """recon_batch.run_reconstruction with method wfbp on the cylinder: HU output on disk."""
    import tifffile
    from KatNet.baseline import recon_batch

    sinogram, geometry = _scan(descending=True)
    geometry.hu_factor = MU
    geometry.flip_x_direction = False
    geometry.detector_cols = sinogram.shape[2]
    geometry.cf1_col_coords = geometry.col_coords

    def fake_load(*args, **kwargs):
        return SimpleNamespace(sinogram=sinogram, volume_shape=(3, 32, 32), geometry=geometry,
                               proj_parser=None, img_parser=None, reference_images=None)

    monkeypatch.setattr(recon_batch, "load_reconstruction_scan", fake_load)
    args = SimpleNamespace(**{**recon_batch.RECON_DEFAULTS, "device": "cpu", "proj_folder": "unused",
                              "output_dir": str(tmp_path), "dicom_subfolder": "case/fd",
                              "save_dicom": False, "wfbp_z_chunk_size": 4})
    failures = recon_batch.run_reconstruction(args, {"wfbp"}, verify_output=True)
    assert failures == {}
    volume = tifffile.imread(tmp_path / "wfbp" / "case" / "fd" / "reconstruction.tiff")
    inside, _ = _radius_masks(geometry)
    assert volume[:, inside].mean() == pytest.approx(0.0, abs=30.0)  # water ~ 0 HU
    assert (tmp_path / "wfbp" / "case" / "fd_report" / "filter_window.png").exists()
