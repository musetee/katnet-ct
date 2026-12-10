"""Known-answer tests for circular and Parker short-scan FDK (KatNet/baseline/recon_circular_fdk.py)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from KatNet.baseline.recon_circular_fdk import reconstruct_circular_fdk, reconstruct_parker_fdk

MU = 0.02
RADIUS = 60.0  # mm; infinite cylinder along z, centred on the rotation axis


def _scan(views_per_turn=180, turns=1, pitch=0.0):
    sod, sdd, rows, cols, du, dw = 500.0, 900.0, 16, 128, 0.006, 1.0
    n_views = views_per_turn * turns
    delta_s = 2.0 * math.pi / views_per_turn
    col = du * (np.arange(cols) - (cols - 1) / 2)
    row = dw * (np.arange(rows) - (rows - 1) / 2)
    d = sod * np.sin(col)
    chord = 2.0 * np.sqrt(np.clip(RADIUS ** 2 - d ** 2, 0.0, None))
    stretch = np.sqrt(sdd ** 2 + row ** 2) / sdd
    sino = np.broadcast_to((MU * stretch[:, None] * chord[None, :]).astype(np.float32), (n_views, rows, cols)).copy()
    steps = np.arange(n_views, dtype=np.float64)
    xy = np.linspace(-80.0, 80.0, 33)
    geometry = SimpleNamespace(
        sod=sod, sdd=sdd, pitch_per_turn_orig=pitch, delta_s=delta_s, lambda_0=0.0, gantry_begin_z=0.0,
        source_pos=delta_s * steps, gantry_movements=pitch * steps / views_per_turn, col_coords=col,
        row_coords=row, detector_psize_u=du, detector_psize_w=dw, projections_per_2pi=views_per_turn,
        x_coord=xy, y_coord=xy, z_coord=np.array([-2.0, 0.0, 2.0]) + (pitch * turns / 2 if pitch else 0.0),
    )
    return sino, geometry


def _inside(geometry, r=40.0):
    yy, xx = np.meshgrid(geometry.y_coord, geometry.x_coord, indexing="ij")
    return np.hypot(xx, yy) < r


@pytest.mark.parametrize("window", ["none", "shepp-logan"])
def test_circular_fdk_recovers_cylinder(window):
    sino, geometry = _scan()
    volume, missing = reconstruct_circular_fdk(sino, geometry, window=window)
    assert volume.shape == (3, 33, 33) and np.isfinite(volume).all()
    assert volume[:, _inside(geometry)].mean() == pytest.approx(MU, rel=0.03)
    yy, xx = np.meshgrid(geometry.y_coord, geometry.x_coord, indexing="ij")
    assert abs(volume[:, (np.hypot(xx, yy) > 68.0) & (np.hypot(xx, yy) < 80.0)].mean()) < 0.05 * MU
    assert missing == pytest.approx(0.0, abs=1e-6)


def test_parker_short_scan_recovers_cylinder():
    sino, geometry = _scan(views_per_turn=180, turns=3, pitch=6.0)
    volume, _ = reconstruct_parker_fdk(sino, geometry, window="none")
    assert volume.shape == (3, 33, 33) and np.isfinite(volume).all()
    assert volume[:, _inside(geometry)].mean() == pytest.approx(MU, rel=0.03)


def test_fan_half_angle():
    from KatNet.baseline.recon_circular_fdk import fan_half_angle_deg
    _, geometry = _scan()
    expected = math.degrees(geometry.detector_psize_u * 64)  # 128 columns centred on the central ray
    assert fan_half_angle_deg(geometry) == pytest.approx(expected)
