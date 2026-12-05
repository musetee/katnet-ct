"""Fit a scanner card's geometry calibration to the vendor images of one scan.

Reconstructs one scan with Katsevich for a sequence of calibration offsets and
keeps the offsets whose reconstruction agrees best with the vendor images in
``--img-folder`` (see ``KatNet.calibration.vendor_fit``):

    python -m KatNet.baseline.calibrate_geometry --proj-folder P --img-folder I --output-dir O --slice-range 72 88

The fitted offsets are written to ``O/<card_id>.csv`` in the format of the
card's calibration file; ``--apply`` also replaces the card's own file. The
scanner geometry is fixed, so one scan per scanner card is enough.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

from KatNet.baseline.calibrate_center import (DISPLAY_WINDOW, _orient, add_reconstruction_arguments,
                                              find_orientation, reconstruct, score)
from KatNet.calibration.vendor_fit import (DEFAULT_STEPS, fit_calibration, read_calibration_notes,
                                          write_calibration_csv)
from KatNet.dataset.geometry import build_geometry_dict
from KatNet.dataset.scanner_cards import select_scanner_card
from KatNet.dataset.scanner_cards.calibration import ALL_PARAMETERS, NEUTRAL_CALIBRATION, PARAMETERS
from KatNet.io import load_reconstruction_scan, save_tiff
from KatNet.logging_utils import add_logging_arguments, configure_logging_from_args

logger = logging.getLogger(__spec__.name if __spec__ is not None else __name__)

# Scores that improve upwards; the others are errors.
MAXIMIZED = {"ssim", "correlation"}


def geometry_with_calibration(loaded, calibration, reverse_projection_order: bool, slices: slice):
    """Rebuild the geometry with other calibration offsets and restrict the output slices."""
    geometry = SimpleNamespace(**build_geometry_dict(
        loaded.proj_parser, loaded.img_parser,
        if_reverse_projection_order=reverse_projection_order, calibration=calibration))
    geometry.z_coord = geometry.z_coord[slices].copy()
    return geometry


def search_figure(path: Path, fit) -> None:
    """Objective against value for every evaluation of each fitted parameter."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(fit.parameters), figsize=(4.2 * len(fit.parameters), 3.6), squeeze=False)
    for axis, name in zip(axes[0], fit.parameters):
        points = [e for e in fit.evaluations if e["parameter"] == name]
        axis.plot([e[name] for e in points], [e[fit.objective] for e in points], "o", alpha=0.7)
        axis.plot([fit.fitted[name]], [fit.fitted_objective], "k*", ms=12)
        axis.set_xlabel(name)
        axis.set_ylabel(fit.objective)
        axis.set_title(f"fitted {fit.fitted[name]:g} (start {fit.start[name]:g})")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def convergence_figure(path: Path, fit) -> None:
    """Value of each parameter after every pass (band: that pass's step), and the objective."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    count = len(fit.parameters) + 1
    figure, axes = plt.subplots(1, count, figsize=(3.8 * count, 3.4), squeeze=False)
    for axis, name in zip(axes[0], fit.parameters):
        points = [t for t in fit.trajectory if t["parameter"] == name]
        passes = [0] + [t["pass_index"] for t in points]
        values = np.array([fit.start[name]] + [t["value"] for t in points])
        steps = np.array([np.nan] + [t["step"] for t in points])
        axis.fill_between(passes, values - steps, values + steps, color="C0", alpha=0.15, lw=0)
        axis.plot(passes, values, "o-")
        axis.set_xticks(passes)
        axis.set_xlabel("pass")
        axis.set_title(f"{name}\n{fit.start[name]:g} -> {fit.fitted[name]:.3f}")
    axis = axes[0][-1]
    axis.plot([e["index"] for e in fit.evaluations], [e[fit.objective] for e in fit.evaluations], ".", color="0.6")
    axis.plot([t["evaluations"] - 1 for t in fit.trajectory], [t["objective"] for t in fit.trajectory], "o-")
    axis.set_xlabel("reconstruction")
    axis.set_ylabel(fit.objective)
    axis.set_title("objective (line: accepted)")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def comparison_figure(path: Path, reference, start, fitted) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = reference.shape[0] // 2
    panels = [(reference[k], "Vendor image", DISPLAY_WINDOW), (start[k], "Start calibration", DISPLAY_WINDOW),
              (fitted[k], "Fitted calibration", DISPLAY_WINDOW),
              (start[k] - reference[k], "Start - vendor", (-200, 200)),
              (fitted[k] - reference[k], "Fitted - vendor", (-200, 200))]
    figure, axes = plt.subplots(1, 5, figsize=(23, 4.8))
    for axis, (image, title, (low, high)) in zip(axes, panels):
        axis.imshow(image, cmap="gray", vmin=low, vmax=high)
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def parse_assignments(option: str, items) -> dict[str, float]:
    values = {}
    for item in items:
        name, _, value = item.partition("=")
        if name not in ALL_PARAMETERS:
            raise SystemExit(f"{option}: unknown parameter {name!r}; expected {', '.join(ALL_PARAMETERS)}")
        values[name] = float(value)
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--proj-folder", required=True)
    parser.add_argument("--img-folder", required=True, help="Vendor image DICOMs: grid and reference")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--if-reverse-projection-order", action="store_true")
    parser.add_argument("--projection-downsample-factor", type=int, default=1)
    parser.add_argument("--slice-range", nargs="+", type=int, default=None, metavar="START STOP",
                        help="Reconstruct and score image slices START:STOP; several pairs fit on several "
                             "segments, e.g. 120 128 190 198 250 258 (default: all)")
    parser.add_argument("--parameters", nargs="+", choices=ALL_PARAMETERS, default=list(PARAMETERS),
                        help="Offsets to fit; the others keep the card's values "
                             "(default: the five offsets, not table_feed_scale)")
    parser.add_argument("--objective", choices=("rmse_hu", "mae_hu", "ssim", "correlation"), default="rmse_hu")
    parser.add_argument("--passes", type=int, default=2, help="Coordinate passes; each halves the steps")
    parser.add_argument("--start-neutral", action="store_true",
                        help="Start from the header values (offsets 0, 0, 1, 1, 1) instead of the card's CSV")
    parser.add_argument("--start", nargs="+", default=[], metavar="NAME=VALUE",
                        help="Start from these offsets (applied after --start-neutral)")
    parser.add_argument("--initial-step", type=float, default=None,
                        help="First-pass step of every parameter (overridden by --steps)")
    parser.add_argument("--steps", nargs="+", default=[], metavar="NAME=STEP",
                        help="Initial search steps, e.g. detector_col_offset=0.25 "
                             f"(default: {', '.join(f'{k}={v:g}' for k, v in DEFAULT_STEPS.items())})")
    parser.add_argument("--round-to", type=float, default=0.0,
                        help="Round the fitted offsets (not table_feed_scale) to a multiple of this value "
                             "(default: no rounding)")
    parser.add_argument("--apply", action="store_true", help="Also write the fitted offsets to the card's CSV")
    parser.add_argument("--save-volumes", action="store_true", help="Write the start and fitted reconstructions")
    add_reconstruction_arguments(parser)
    add_logging_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    configure_logging_from_args(args, default_log_file=output / "katnet.log")
    steps = {name: args.initial_step for name in PARAMETERS} if args.initial_step else {}  # offsets only
    steps.update(parse_assignments("--steps", args.steps))
    start_values = parse_assignments("--start", args.start)

    reverse = args.if_reverse_projection_order
    loaded = load_reconstruction_scan(args.proj_folder, img_folder=args.img_folder, reverse_projection_order=reverse,
                                      projection_downsample_factor=args.projection_downsample_factor)
    card = select_scanner_card(str(loaded.proj_parser.Manufacturer).upper(),
                               str(getattr(loaded.img_parser, "ManufacturerModelName", "Unknown")))
    start = NEUTRAL_CALIBRATION if args.start_neutral else loaded.geometry.calibration
    start = replace(start, **start_values)
    bounds = args.slice_range or [0, loaded.volume_shape[0]]
    if len(bounds) % 2:
        raise SystemExit("--slice-range needs START STOP pairs")
    segments = [slice(bounds[i], bounds[i + 1]) for i in range(0, len(bounds), 2)]
    reference = np.concatenate([loaded.reference_images[segment] for segment in segments])
    state = {}

    def evaluate(calibration):
        # Each segment is reconstructed on its own; the orientation found on the first one applies to all.
        volumes = []
        for segment in segments:
            volume = reconstruct(loaded, geometry_with_calibration(loaded, calibration, reverse, segment), args)
            if "orientation" not in state:
                state["orientation"] = find_orientation(volume, loaded.reference_images[segment])
            volumes.append(_orient(volume, state["orientation"]))
        volume = np.ascontiguousarray(np.concatenate(volumes))
        state.setdefault("start_volume", volume)
        state["last_volume"] = volume
        return score(volume, reference)

    fit = fit_calibration(evaluate, start, parameters=args.parameters, objective=args.objective,
                          maximize=args.objective in MAXIMIZED, steps=steps, passes=args.passes)
    fitted = dict(fit.fitted)
    if args.round_to > 0:
        fitted = {name: round(value / args.round_to) * args.round_to if name in PARAMETERS else value
                  for name, value in fitted.items()}

    if fitted == fit.start:  # nothing moved (e.g. --passes 0): the start reconstruction is final
        final_scores = {key: fit.evaluations[0][key] for key in ("rmse_hu", "mae_hu", "correlation", "ssim")}
        final_volume = state["start_volume"]
    else:  # reconstruct once more with the values written to the CSV
        final_scores = evaluate(replace(start, **fitted, source="fitted"))
        final_volume = state["last_volume"]

    case = "/".join(Path(args.proj_folder).resolve().parts[-3:])
    notes = read_calibration_notes(card.calibration_file)
    for name in args.parameters:
        if fitted[name] != fit.start[name]:
            notes[name] = (f"fitted to vendor images of {case} "
                           f"({args.objective}, KatNet.baseline.calibrate_geometry, {date.today().isoformat()})")
    csv_path = write_calibration_csv(output / f"{card.calibration_file.name}", fitted, notes)
    logger.info("Fitted calibration written to %s", csv_path)
    if args.apply:
        write_calibration_csv(card.calibration_file, fitted, notes)
        logger.info("Updated scanner card calibration %s", card.calibration_file)

    k = reference.shape[0] // 2
    comparison_figure(output / "comparison.png", reference, state["start_volume"], final_volume)
    search_figure(output / "search.png", fit)
    convergence_figure(output / "convergence.png", fit)
    np.savez_compressed(output / "middle_slices.npz", reference=reference[k], start=state["start_volume"][k],
                        fitted=final_volume[k])
    if args.save_volumes:
        save_tiff(output / "recon_start.tiff", state["start_volume"])
        save_tiff(output / "recon_fitted.tiff", final_volume)
        save_tiff(output / "vendor.tiff", reference)

    start_scores = next(e for e in fit.evaluations if e["index"] == 0)
    report = dict(
        scanner_card=card.card_id, calibration_file=str(card.calibration_file), applied=args.apply,
        proj_folder=args.proj_folder, img_folder=args.img_folder,
        slice_ranges=[[segment.start, segment.stop] for segment in segments],
        reference_orientation=dict(transpose=state["orientation"][0], flips=list(state["orientation"][1])),
        start=fit.start, fitted_unrounded=fit.fitted, fitted=fitted, round_to=args.round_to,
        start_scores={key: start_scores[key] for key in ("rmse_hu", "mae_hu", "correlation", "ssim")},
        fitted_scores=final_scores, fit=fit.to_dict(),
    )
    (output / "report.json").write_text(json.dumps(report, indent=1))
    logger.info("Start  %s: %s", ", ".join(f"{n}={fit.start[n]:g}" for n in ALL_PARAMETERS), report["start_scores"])
    logger.info("Fitted %s: %s", ", ".join(f"{n}={fitted[n]:g}" for n in ALL_PARAMETERS), final_scores)
    logger.info("Wrote %s (%d reconstructions)", output / "report.json", len(fit.evaluations) + 1)


if __name__ == "__main__":
    main()
