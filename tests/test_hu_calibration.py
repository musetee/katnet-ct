"""Tests for the two-ROI linear HU calibration."""
import csv
from pathlib import Path

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

from KatNet.calibration import hu_calibration as hc


def _phantom(shape=(8, 64, 64)):
    """Volume in HU: air (-1000) background with a soft-tissue (+40) disc."""
    z, h, w = shape
    yy, xx = np.mgrid[:h, :w]
    disc = (xx - 32) ** 2 + (yy - 32) ** 2 <= 15 ** 2
    vol = np.full(shape, -1000.0)
    vol[:, disc] = 40.0
    return vol


def _case(tmp_path, **extra):
    values = dict(case_name="L001", reconstruction_path=tmp_path / "rec.tiff",
                  reference_path=tmp_path / "ref", output_file=tmp_path / "factors.csv",
                  roi_1_begin=1, roi_2_begin=1, roi_depth=3,
                  roi_1_center=[32, 32], roi_1_diameter=10,
                  roi_2_center=[4, 4], roi_2_diameter=4)
    values.update(extra)
    return hc.case_from_mapping(values)


def test_calculate_case_recovers_affine_map(tmp_path):
    ref = _phantom()
    a_true, b_true = 2500.0, -1030.0
    rec = (ref - b_true) / a_true  # raw values with a known affine relation to HU
    result = hc.calculate_case(_case(tmp_path), reconstruction=rec, reference=ref)
    assert result["a"] == pytest.approx(a_true, rel=1e-9)
    assert result["b"] == pytest.approx(b_true, abs=1e-6)
    np.testing.assert_allclose(result["a"] * rec + result["b"], ref, atol=1e-6)


def test_equal_roi_means_are_rejected(tmp_path):
    flat = np.zeros((8, 64, 64))
    with pytest.raises(ValueError, match="equal"):
        hc.calculate_case(_case(tmp_path), reconstruction=flat, reference=flat)


def test_roi_outside_volume_is_rejected():
    with pytest.raises(IndexError):
        hc.cylindrical_roi_mean(np.zeros((4, 8, 8)), begin=2, depth=5, center=(4, 4), diameter=2)


def test_apply_factors_from_another_case(tmp_path):
    factors = tmp_path / "factors.csv"
    with factors.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=hc.CSV_FIELDS)
        writer.writeheader()
        writer.writerow({field: "" for field in hc.CSV_FIELDS} | {"case_name": "L110", "a": "2", "b": "-5"})
    raw = np.arange(2 * 4 * 4, dtype=np.float32).reshape(2, 4, 4)
    tifffile.imwrite(tmp_path / "rec.tiff", raw)
    case = hc.case_from_mapping(dict(case_name="L014", reconstruction_path=tmp_path / "rec.tiff",
                                     calibration_factor_file=factors, factor_case="L110",
                                     saving_folder=tmp_path / "out"))
    result = hc.run_case(case)
    assert (result["a"], result["b"]) == (2.0, -5.0)
    np.testing.assert_allclose(tifffile.imread(Path(result["calibrated_path"])), 2 * raw - 5)


def test_missing_factor_row_names_the_case(tmp_path):
    factors = tmp_path / "factors.csv"
    factors.write_text("case_name,a,b\nL110,2,-5\n", encoding="utf-8")
    with pytest.raises(KeyError, match="L014"):
        hc.load_calibration_factors(factors, "L014")
