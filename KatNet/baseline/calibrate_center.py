"""Learn the detector column centre with diffct and compare Katsevich reconstructions.

Default mode learns the centre of one scan from its projections, then
reconstructs with the scanner card centre and with the learned centre and
scores both against the vendor images in ``--img-folder``:

    python -m KatNet.baseline.calibrate_center --proj-folder P --img-folder I --output-dir O

``--centers`` (absolute) or ``--center-offsets`` (relative to the scanner
card) skips learning and scores the given centres instead, for example to
sweep the centre around the learned value.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

from KatNet.calibration import learn_detector_cols_center
from KatNet.dataset.geometry import build_geometry_dict
from KatNet.io import load_reconstruction_scan, save_tiff
from KatNet.logging_utils import add_logging_arguments, configure_logging_from_args
from KatNet.model import KatNet

logger = logging.getLogger(__spec__.name if __spec__ is not None else __name__)

DISPLAY_WINDOW = (-160.0, 240.0)


def geometry_with_center(loaded, center: float, reverse_projection_order: bool, slices: slice):
    """Rebuild the geometry with another column centre and restrict the output slices."""
    from types import SimpleNamespace

    geometry = SimpleNamespace(**build_geometry_dict(
        loaded.proj_parser, loaded.img_parser,
        if_reverse_projection_order=reverse_projection_order, detector_cols_center=center))
    geometry.z_coord = geometry.z_coord[slices].copy()
    return geometry


def reconstruct(loaded, geometry, args) -> np.ndarray:
    """Katsevich reconstruction in HU, (z, y, x)."""
    device = torch.device(args.device)
    model = KatNet(filter_name=args.filter_name, cf5_col_chunk=args.cf5_col_chunk,
                   backproject_lambda_chunk_size=args.backproject_lambda_chunk_size).to(device).eval()
    sinogram = torch.as_tensor(loaded.sinogram, dtype=torch.float32, device="cpu")
    with torch.inference_mode():
        volume = model(sinogram=sinogram, geometry=geometry, recon_num=len(geometry.z_coord), device=device,
                       hu_calibration=False, z_chunk_size=args.z_chunk_size, cf_batch_size=args.cf_batch_size,
                       out_dir=args.output_dir, stream_filtering=args.stream_filtering)
    volume = volume.cpu().numpy().astype(np.float32)
    return 1000.0 * (volume - geometry.hu_factor) / geometry.hu_factor


def _orientations():
    for transpose in (False, True):
        for flips in ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)):
            yield transpose, flips


def _orient(volume: np.ndarray, orientation) -> np.ndarray:
    transpose, flips = orientation
    if transpose:
        volume = volume.transpose(0, 2, 1)
    return np.flip(volume, axis=flips) if flips else volume


def _field_of_view(shape) -> np.ndarray:
    rows, cols = shape[-2:]
    y, x = np.ogrid[:rows, :cols]
    radius = 0.5 * min(rows, cols) - 2
    return (y - (rows - 1) / 2) ** 2 + (x - (cols - 1) / 2) ** 2 <= radius ** 2


def find_orientation(volume: np.ndarray, reference: np.ndarray):
    """Axis order and flips that best align a reconstruction with the vendor images."""
    mask = _field_of_view(reference.shape)
    best, best_score = None, -np.inf
    for orientation in _orientations():
        moved = _orient(volume, orientation)
        if moved.shape != reference.shape:
            continue
        score = np.corrcoef(moved[:, mask].ravel(), reference[:, mask].ravel())[0, 1]
        if score > best_score:
            best, best_score = orientation, score
    if best is None:
        raise ValueError(f"Reconstruction {volume.shape} cannot be aligned with reference {reference.shape}")
    logger.info("Reference orientation: transpose=%s, flips=%s (correlation %.4f)", *best, best_score)
    return best


def score(volume: np.ndarray, reference: np.ndarray) -> dict:
    """Agreement with the vendor images inside the in-plane field of view."""
    from skimage.metrics import structural_similarity

    mask = _field_of_view(reference.shape)
    a, b = volume[:, mask], reference[:, mask]
    difference = a - b
    low, high = -1000.0, 1000.0
    clipped_a = np.where(mask, np.clip(volume, low, high), low)
    clipped_b = np.where(mask, np.clip(reference, low, high), low)
    ssim = np.mean([structural_similarity(x, y, data_range=high - low) for x, y in zip(clipped_a, clipped_b)])
    return dict(rmse_hu=float(np.sqrt(np.mean(difference ** 2))), mae_hu=float(np.mean(np.abs(difference))),
                correlation=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), ssim=float(ssim))


def comparison_figure(path: Path, reference, default, learned, centers, history):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = reference.shape[0] // 2
    panels = [(reference[k], "Vendor image", DISPLAY_WINDOW),
              (default[k], f"Scanner card centre {centers[0]:.3f}", DISPLAY_WINDOW),
              (learned[k], f"Learned centre {centers[1]:.3f}", DISPLAY_WINDOW),
              (default[k] - reference[k], "Scanner card - vendor", (-200, 200)),
              (learned[k] - reference[k], "Learned - vendor", (-200, 200))]
    figure, axes = plt.subplots(1, 6, figsize=(27, 4.8))
    for axis, (image, title, (low, high)) in zip(axes, panels):
        axis.imshow(image, cmap="gray", vmin=low, vmax=high)
        axis.set_title(title)
        axis.axis("off")
    axes[-1].plot([h["center"] for h in history], "o-")
    axes[-1].set_xlabel("round")
    axes[-1].set_ylabel("detector column centre")
    axes[-1].set_title("diffct centre estimate")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--proj-folder", required=True)
    parser.add_argument("--img-folder", required=True, help="Vendor image DICOMs: grid and reference")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--if-reverse-projection-order", action="store_true")
    parser.add_argument("--projection-downsample-factor", type=int, default=1)
    parser.add_argument("--slice-range", nargs=2, type=int, default=None, metavar=("START", "STOP"),
                        help="Reconstruct and score image slices START:STOP (default: all)")
    given = parser.add_mutually_exclusive_group()
    given.add_argument("--centers", nargs="+", type=float, default=None,
                       help="Score these detector column centres instead of learning one")
    given.add_argument("--center-offsets", nargs="+", type=float, default=None,
                       help="Score the scanner card centre plus these offsets instead of learning one")
    parser.add_argument("--half-slab-mm", type=float, default=40.0)
    parser.add_argument("--slab-center-mm", type=float, default=None)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--cgls-iterations", type=int, default=10)
    parser.add_argument("--no-compare", action="store_true", help="Only learn the centre")
    parser.add_argument("--save-volumes", action="store_true", help="Write each reconstruction as TIFF")
    add_reconstruction_arguments(parser)
    add_logging_arguments(parser)
    return parser.parse_args()


def add_reconstruction_arguments(parser: argparse.ArgumentParser) -> None:
    """Katsevich options of ``reconstruct``."""
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--filter-name", default="none")
    parser.add_argument("--cf5-col-chunk", type=int, default=128)
    parser.add_argument("--cf-batch-size", type=int, default=256)
    parser.add_argument("--z-chunk-size", type=int, default=4)
    parser.add_argument("--backproject-lambda-chunk-size", type=int, default=64)
    parser.add_argument("--stream-filtering", action="store_true")


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    configure_logging_from_args(args, default_log_file=output / "katnet.log")
    reverse = args.if_reverse_projection_order
    loaded = load_reconstruction_scan(args.proj_folder, img_folder=args.img_folder, reverse_projection_order=reverse,
                                      projection_downsample_factor=args.projection_downsample_factor)
    card_center = float(loaded.geometry.detector_cols_center)
    depth = loaded.volume_shape[0]
    slices = slice(*(args.slice_range or (0, depth)))
    reference = loaded.reference_images[slices]
    report = dict(scanner=loaded.geometry.scanner, scanner_card_center=card_center,
                  dicom_central_element=[float(v) for v in loaded.proj_parser.det_central_element],
                  slice_range=[slices.start, slices.stop])

    if args.center_offsets is not None:
        args.centers = [card_center + offset for offset in args.center_offsets]
    if args.centers is None:
        calibration = learn_detector_cols_center(
            loaded, reverse_projection_order=reverse, half_slab_mm=args.half_slab_mm,
            slab_center_mm=args.slab_center_mm, rounds=args.rounds, cgls_iterations=args.cgls_iterations,
            device=args.device)
        report["calibration"] = calibration.to_dict()
        logger.info("Learned detector column centre %.4f (scanner card %.4f, shift %+.4f)",
                    calibration.detector_cols_center, card_center, calibration.detector_cols_center - card_center)
        centers = [] if args.no_compare else [card_center, calibration.detector_cols_center]
    else:
        centers = list(args.centers)

    volumes, orientation = {}, None
    for center in centers:
        volume = reconstruct(loaded, geometry_with_center(loaded, center, reverse, slices), args)
        if orientation is None:
            orientation = find_orientation(volume, reference)
            report["reference_orientation"] = dict(transpose=orientation[0], flips=list(orientation[1]))
        volume = np.ascontiguousarray(_orient(volume, orientation))
        report.setdefault("scores", []).append(dict(center=center, **score(volume, reference)))
        logger.info("Centre %.4f: %s", center, report["scores"][-1])
        if args.save_volumes:
            save_tiff(output / f"recon_center_{center:.4f}.tiff", volume)
        volumes[center] = volume

    if args.centers is None and centers:
        comparison_figure(output / "comparison.png", reference, volumes[centers[0]], volumes[centers[1]],
                          centers, report["calibration"]["history"])
        k = reference.shape[0] // 2
        np.savez_compressed(output / "middle_slices.npz", reference=reference[k],
                            scanner_card=volumes[centers[0]][k], learned=volumes[centers[1]][k],
                            centers=np.array(centers))
    (output / "report.json").write_text(json.dumps(report, indent=1))
    logger.info("Wrote %s", output / "report.json")


if __name__ == "__main__":
    main()
