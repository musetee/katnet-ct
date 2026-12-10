"""Tests for the frequency-split hybrid (KatNet/baseline/fs_hybrid.py)."""
import subprocess
import sys

import numpy as np
import pytest

from KatNet.baseline.fs_hybrid import build_radial_cosine_lowpass_2d, fuse_frequency_split_2d

DX = 0.5  # mm; Nyquist 1.0 cycles/mm


def _wave(f_cyc_mm, n=64, phase=0.0):
    x = np.arange(n) * DX
    return np.broadcast_to(np.cos(2 * np.pi * f_cyc_mm * x + phase)[None, None, :], (2, n, n)).astype(np.float32)


def test_lowpass_shape():
    w = build_radial_cosine_lowpass_2d(64, 64, DX)
    assert w.shape == (64, 33)
    assert w[0, 0] == 1.0 and w.min() >= 0.0 and w.max() <= 1.0
    fr = np.hypot(np.fft.fftfreq(64, DX)[:, None], np.fft.rfftfreq(64, DX)[None, :])
    assert np.all(w[fr <= 0.10] == 1.0) and np.all(w[fr >= 0.20] == 0.0)
    with pytest.raises(ValueError):
        build_radial_cosine_lowpass_2d(8, 8, DX, f_lo_cyc_mm=0.2, f_hi_cyc_mm=0.1)


def test_low_frequencies_come_from_exact_and_high_from_redundant():
    low, high = 0.0625, 0.5  # cycles/mm, on the FFT grid
    exact = 100.0 + _wave(low) + _wave(high, phase=1.0)
    redundant = 40.0 + 3.0 * _wave(low) + _wave(high)
    hybrid = fuse_frequency_split_2d(exact, redundant, DX)
    np.testing.assert_allclose(hybrid, 100.0 + _wave(low) + _wave(high), atol=1e-4)


def test_identical_inputs_pass_through_unchanged():
    volume = np.random.default_rng(0).normal(0.0, 50.0, (3, 40, 48)).astype(np.float32)
    np.testing.assert_allclose(fuse_frequency_split_2d(volume, volume, DX), volume, atol=1e-4)
    with pytest.raises(ValueError):
        fuse_frequency_split_2d(volume, volume[:2], DX)


def test_command_line_fuses_two_tiffs(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    exact, redundant = 10.0 + _wave(0.5), _wave(0.5)
    tifffile.imwrite(tmp_path / "kat.tiff", exact)
    tifffile.imwrite(tmp_path / "wfbp.tiff", redundant)
    out = tmp_path / "hybrid.tiff"
    subprocess.run([sys.executable, "-m", "KatNet.baseline.fs_hybrid", "--exact", str(tmp_path / "kat.tiff"),
                    "--redundant", str(tmp_path / "wfbp.tiff"), "--pixel-spacing", str(DX), "--output", str(out)],
                   check=True)
    np.testing.assert_allclose(tifffile.imread(out), 10.0 + _wave(0.5), atol=1e-4)
    assert (tmp_path / "hybrid_summary.json").exists()
