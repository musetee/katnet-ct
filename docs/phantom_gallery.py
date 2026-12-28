"""Reproduce the README gallery on a CPU using a synthetic helical scan.

Run from the repository root after installing katnet-ct. No DICOMs, trained
weights or optional projectors are needed. All distances are in mm.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from KatNet import katsevich_reconstruct_pipeline
from KatNet.baseline.fs_hybrid import fuse_frequency_split_2d
from KatNet.baseline.rebinning import rebin_helical_to_fan_beam_torch
from KatNet.baseline.recon_fdk import backproject_helical_fdk, filter_all_projections
from KatNet.baseline.recon_rebin_fanbeam_curved import (
    curved_fanbeam_backprojection_torch, ramp_filter_curved_sinogram,
)
from KatNet.baseline.recon_wfbp import reconstruct_stierstorfer_wfbp

MU = 0.02  # Reference linear attenuation in mm^-1.
DX = 0.3125
SIDE = 512


def rods():
    """Infinite cylinders along z, specified by x, y, radius and additive attenuation / MU."""
    yield 0, 0, 70, 1.28
    yield 0, 0, 68, -0.28
    yield 0, 0, 40, -0.22
    for i, contrast in enumerate((0.55, -0.60, -0.25, 0.16, 0.36, -0.48,
                                  0.60, -0.36, 0.26, -0.74, 0.43, -0.16)):
        a = i * np.pi / 6
        yield 54 * np.cos(a), 54 * np.sin(a), 8, contrast
    # Six groups of rods on triangular lattices with decreasing diameters.
    for i, radius in enumerate((3.3, 2.65, 2.1, 1.65, 1.3, 1.0)):
        a = i * np.pi / 3 + np.pi / 6
        for row in range(int(26 / (np.sqrt(12) * radius)) + 1):
            u = 10 + np.sqrt(12) * radius * row
            for col in range(row + 1):
                v = (col - row / 2) * 4 * radius
                if np.hypot(u, v) + radius < 39:
                    x = u * np.cos(a) - v * np.sin(a)
                    y = u * np.sin(a) + v * np.cos(a)
                    yield x, y, radius, 0.74


def scan():
    """Analytic ray integrals on a curved detector and the central slice at pixel centres."""
    sod, sdd, feed = 480.0, 900.0, 22.0
    per_turn, rows, cols = 420, 24, 256
    du, dw = 0.7 / sod, 1.6 * sdd / sod
    # The origin of the helix is z = 0 at angle zero. Store view offsets separately.
    start = -2 * np.pi
    angle = np.arange(2 * per_turn) * (2 * np.pi / per_turn)
    gamma = (np.arange(cols) - (cols - 1) / 2) * du
    w = (np.arange(rows) - (rows - 1) / 2) * dw
    xy = (np.arange(SIDE) - (SIDE - 1) / 2) * DX
    x, y = np.meshgrid(xy, xy)
    # Unit normal to each ray in the transverse plane.
    beta = start + angle[:, None] - gamma
    nx, ny = -np.sin(beta), np.cos(beta)
    offset = sod * np.sin(gamma)
    integral = np.zeros_like(beta)
    reference = np.zeros_like(x)
    for cx, cy, r, contrast in rods():
        d = offset - cx * nx - cy * ny
        integral += contrast * 2 * np.sqrt(np.maximum(r**2 - d**2, 0))
        reference += contrast * ((x - cx)**2 + (y - cy)**2 <= r**2)
    # Extend the transverse chord to the length along the oblique ray.
    sino = MU * integral[:, None, :] * np.hypot(1, w / sdd)[None, :, None]
    geom = SimpleNamespace(
        detector_mode="curve", detector_rows=rows, detector_cols=cols,
        detector_psize_u=du, detector_psize_w=dw, col_coords=gamma, row_coords=w,
        cf1_row_coords=w, cf1_col_coords=gamma + du / 2,
        sod=sod, sdd=sdd, projections_per_2pi=per_turn, total_projs=len(angle),
        delta_s=angle[1], lambda_0=start, source_pos=angle, pitch_per_turn_orig=feed,
        gantry_begin_z=feed * start / (2 * np.pi),
        gantry_movements=feed * angle / (2 * np.pi),
        x_coord=xy, y_coord=xy, z_coord=np.array([0.0]),
    )
    return sino.astype(np.float32), geom, MU * reference[None]


def single_slice_fbp(sino, g):
    fan = rebin_helical_to_fan_beam_torch(
        sino, angles_count=g.total_projs, angles_per_2pi=g.projections_per_2pi,
        nu=g.detector_cols, nv=g.detector_rows, dsd=g.sdd, dso=g.sod,
        du=g.detector_psize_u, dv=g.detector_psize_w, dv_rebinned=1.0,
        pitch=g.pitch_per_turn_orig, z_pos=g.gantry_begin_z + g.gantry_movements,
        z_resampled=g.z_coord, u_coords=g.col_coords, v_coords=g.row_coords,
        device="cpu", angle_batch_size=32,
    )
    filtered = ramp_filter_curved_sinogram(fan, g.detector_psize_u, fan_angles=g.col_coords)
    return curved_fanbeam_backprojection_torch(
        filtered, angles=g.lambda_0 + g.source_pos[:g.projections_per_2pi], fan_angles=g.col_coords,
        x_coords=g.x_coord, y_coords=g.y_coord, sod=g.sod, z_chunk_size=1,
        device="cpu", backprojection_weight="distance_squared",
    )


@torch.inference_mode()
def reconstruct(sino, g):
    """Use one sinogram (views, rows, columns) for all four analytical methods."""
    kat = katsevich_reconstruct_pipeline(
        torch.from_numpy(sino), g, device="cpu", hu_calibration=False,
        filter_name="none", backproject_lambda_chunk_size=16,
    ).numpy()
    rebin = single_slice_fbp(sino, g)
    options = dict(device=torch.device("cpu"), dtype=torch.float32, view_chunk_size=16)
    flat = filter_all_projections(sino, g, filter_name="ram-lak", **options)
    fdk = backproject_helical_fdk(*flat, g, z_chunk_size=1, **options).numpy()
    wfbp, missing = reconstruct_stierstorfer_wfbp(
        sino, g, window="ram-lak", theta_chunk_size=8, fov_check_radius_mm=70,
    )
    if missing:
        raise ValueError(f"WFBP coverage incomplete inside phantom ({missing:.2%})")
    return {
        "Katsevich": kat,
        "CB-SSRB + FBP": rebin,
        "Helical FDK": fdk,
        "WFBP": wfbp,
        "FS-Hybrid": fuse_frequency_split_2d(kat, wfbp, DX),
    }


def plot_gallery(images, path):
    """Show the same field of view, enlargement and display window for every method."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    bg, white, gold = "#101112", "#f3f0e9", "#eab574"
    gray = LinearSegmentedColormap.from_list("slice", [bg, "#ffffff"])
    fig = Figure(figsize=(12, 6.35), dpi=160, facecolor=bg)
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set(xlim=(0, 1200), ylim=(635, 0))
    canvas.set_axis_off()
    # Pixel boundaries of the 20 mm crop in the original 160 mm field.
    x0, y0, n = 300, 178, 64
    for i, (name, volume) in enumerate(images.items()):
        x, y = 16 + 400 * (i % 3), 9 + 279 * (i // 3)
        if volume.shape != (1, SIDE, SIDE) or not np.isfinite(volume).all():
            raise ValueError(f"Unexpected output for {name}")
        hu = (volume[0] / MU - 1) * 1000
        canvas.text(x + 13, y + 29, name, color=white, fontsize=16.5, family="DejaVu Sans")
        for data, left, top, size in [(hu, x, y + 41, 234),
                                      (hu[y0:y0+n, x0:x0+n], x + 240, y + 92, 130)]:
            canvas.imshow(data, extent=(left, left+size, top+size, top), cmap=gray,
                          origin="upper", vmin=-800, vmax=600, interpolation="nearest")
        scale = 234 / SIDE
        for left, top, size in [
            (x + x0 * scale, y + 41 + y0 * scale, n * scale),
            (x + 240, y + 92, 130),
        ]:
            canvas.add_patch(Rectangle((left, top), size, size, fill=False, lw=1.0, ec=gold))
    canvas.plot([30, 1170], [564, 564], color="#343739", lw=1)
    for x, text in [(30, "Synthetic phantom"), (392, "160 mm field   /   20 mm detail"),
                    (933, "−800 to +600 HU")]:
        canvas.text(x, 608, text, fontsize=13.5, color="#c6cbcc", family="DejaVu Sans")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    sinogram, geometry, truth = scan()
    slices = {"Reference": truth, **reconstruct(sinogram, geometry)}
    output = Path("outputs/phantom/gallery.png")
    plot_gallery(slices, output)
    print(f"Saved {output}")
