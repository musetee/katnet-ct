"""Rebuild the offline Gaussian viewer from synthetic projections on the CPU.

From the repository root run
    python -m examples.differentiability.build_phantom_viewer [--check]
No scanner data, trained weights or network access are required.
"""
import argparse
import base64
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .synthetic_helix import Fixture, analytic_sinogram, recon

PAGE = Path(__file__).resolve().parents[2] / "docs" / "katnet_gaussian_phantom.html"
# Voxel centres run from -15 to +15 mm, including the origin and both end planes.
GRID = replace(Fixture(), vol=(61,) * 3, spacing=(0.5,) * 3)
SCALE = 1_000_000
TAG = '<script id="reconData" type="application/octet-stream">'


@torch.no_grad()
def reconstruct(blobs):
    """Use the example's projection and reconstruction operators in small z slabs."""
    fx = replace(GRID, blobs=blobs)
    sino = analytic_sinogram(fx)
    depth, height, width = fx.vol
    slabs = []
    for first in range(0, depth, 5):
        count = min(5, depth - first)
        slab = replace(fx, vol=(count, height, width))
        z = (first + (count - depth) / 2) * fx.spacing[0]
        slabs.append(recon(slab, sino, iso_z=z, window="none").numpy())
    return np.concatenate(slabs)


def encode(volumes):
    """Store 16-bit spatial differences, low bytes then high bytes for compression."""
    scaled = np.rint(volumes * SCALE)
    # Differences are lossless after rounding to the nearest 1e-6 a.u.
    for axis in (3, 2, 1):
        scaled = np.diff(scaled, axis=axis, prepend=0)
    if not np.isfinite(scaled).all() or np.max(np.abs(scaled)) >= 2**15:
        raise ValueError("Invalid spatial difference")
    data = scaled.astype("<i2").view(np.uint8).reshape(-1, 2).T
    return base64.b64encode(data.tobytes()).decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the embedded data without writing")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    page = PAGE.read_text(encoding="utf-8")
    if page.count(TAG) != 1:
        raise ValueError("Expected one embedded reconstruction in the viewer")
    head, tail = page.split(TAG)
    old, foot = tail.split("</script>", 1)
    # A fixed geometry and linear filter allow interactive component switches.
    volumes = np.stack([reconstruct((blob,)) for blob in GRID.blobs])
    np.testing.assert_allclose(volumes.sum(axis=0), reconstruct(GRID.blobs), rtol=0, atol=1e-10)
    data = encode(volumes)
    if args.check:
        if old.strip() != data:
            raise SystemExit("The viewer data differ from the reconstructed volumes")
        print("Verified all three embedded volumes and their sum.")
    else:
        PAGE.write_text(head + TAG + "\n" + data + "\n</script>" + foot, encoding="utf-8")
        print("Updated the Gaussian phantom reconstruction.")


if __name__ == "__main__":
    main()
