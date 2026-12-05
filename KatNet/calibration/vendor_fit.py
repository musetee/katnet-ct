"""Fit the geometry calibration of a scanner card to vendor images.

The five offsets of ``calibration/<card_id>.csv`` are found by minimizing the
disagreement between a Katsevich reconstruction and the vendor images of one
scan. Each evaluation is one analytic reconstruction, so the search uses few
of them: a coordinate search that, for one parameter at a time, brackets the
minimum on a grid of ``step`` and refines it with the vertex of a parabola
through the bracketing points. Later passes halve the steps.

The scanner geometry is fixed, so offsets fitted on one scan apply to every
scan reconstructed with that card.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Sequence

from KatNet.dataset.scanner_cards.calibration import ALL_PARAMETERS, OPTIONAL_PARAMETERS, PARAMETERS, GeometryCalibration

logger = logging.getLogger(__name__)

# Initial search step of each parameter: half a detector column or row, one
# index step (half a voxel), and 0.2% of the table feed.
DEFAULT_STEPS = {
    "detector_col_offset": 0.5, "detector_row_offset": 0.5,
    "x_index_offset": 1.0, "y_index_offset": 1.0, "z_index_offset": 1.0,
    "table_feed_scale": 0.002,
}


@dataclass
class CalibrationFit:
    start: dict
    fitted: dict
    start_objective: float
    fitted_objective: float
    objective: str
    parameters: list[str]
    evaluations: list[dict] = field(default_factory=list)
    # One entry per parameter update: pass, parameter, step, value, objective.
    trajectory: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _key(values: dict) -> tuple:
    return tuple(round(float(values[name]), 8) for name in ALL_PARAMETERS)


def fit_calibration(
    evaluate: Callable[[GeometryCalibration], dict],
    start: GeometryCalibration,
    *,
    parameters: Sequence[str] = PARAMETERS,
    objective: str = "rmse_hu",
    maximize: bool = False,
    steps: dict | None = None,
    passes: int = 2,
    max_expansions: int = 4,
    tolerance: float = 0.02,
) -> CalibrationFit:
    """Coordinate search over ``parameters``, starting at ``start``.

    ``evaluate`` reconstructs with a calibration and returns a dict of scores;
    ``objective`` names the score to minimize (or maximize). Each parameter
    moves at most ``max_expansions`` steps beyond its first bracket per pass.
    All ``passes`` passes run, since a parameter that stays put at one step
    can still move at the next, finer step. A parabola vertex closer than
    ``tolerance`` times the parameter's initial step to the bracket centre is not
    evaluated.
    """
    unknown = [name for name in parameters if name not in ALL_PARAMETERS]
    if unknown:
        raise ValueError(f"Unknown calibration parameter(s) {', '.join(unknown)}; "
                         f"expected {', '.join(ALL_PARAMETERS)}")
    steps = {**DEFAULT_STEPS, **(steps or {})}
    sign = -1.0 if maximize else 1.0
    cache: dict[tuple, dict] = {}
    evaluations: list[dict] = []
    trajectory: list[dict] = []

    def cost(values: dict, parameter: str = "") -> float:
        key = _key(values)
        if key not in cache:
            calibration = replace(start, **values, source=f"{start.source} (fit)")
            scores = evaluate(calibration)
            cache[key] = dict(**{name: float(values[name]) for name in ALL_PARAMETERS}, **scores)
            evaluations.append(dict(cache[key], parameter=parameter, index=len(evaluations)))
            logger.info("Evaluation %d (%s): %s -> %s=%.4f", len(evaluations), parameter or "start",
                        ", ".join(f"{name}={values[name]:g}" for name in parameters), objective, scores[objective])
        return sign * cache[key][objective]

    current = {name: float(getattr(start, name)) for name in ALL_PARAMETERS}
    start_values = dict(current)
    best = cost(current)
    for pass_index in range(passes):
        largest_move = 0.0
        for name in parameters:
            step = steps[name] / 2 ** pass_index

            def at(value):
                return cost({**current, name: value}, name)

            middle = current[name]
            left, right = at(middle - step), at(middle + step)
            centre = best
            for _ in range(max_expansions):
                if centre <= left and centre <= right:
                    break
                if left < right:
                    middle, centre, right = middle - step, left, centre
                    left = at(middle - step)
                else:
                    middle, centre, left = middle + step, right, centre
                    right = at(middle + step)
            candidates = {middle: centre, middle - step: left, middle + step: right}
            curvature = left - 2 * centre + right
            if curvature > 0:
                vertex = middle + 0.5 * step * (left - right) / curvature
                vertex = min(max(vertex, middle - step), middle + step)
                if abs(vertex - middle) > tolerance * steps[name]:
                    candidates[vertex] = at(vertex)
            value = min(candidates, key=candidates.get)
            move = value - current[name]
            largest_move = max(largest_move, abs(move))
            current[name], best = value, candidates[value]
            trajectory.append(dict(pass_index=pass_index + 1, parameter=name, step=step, value=value, move=move,
                                   objective=sign * best, evaluations=len(evaluations)))
            logger.info("Pass %d (step %g), %s = %.4f (moved %+.4f, %s %.4f)",
                        pass_index + 1, step, name, value, move, objective, sign * best)
        logger.info("Pass %d done: largest move %.4f", pass_index + 1, largest_move)
    return CalibrationFit(start=start_values, fitted=current, start_objective=sign * cost(start_values),
                          fitted_objective=sign * best, objective=objective, parameters=list(parameters),
                          evaluations=evaluations, trajectory=trajectory)


def read_calibration_notes(path: Path) -> dict[str, str]:
    """Notes column of a calibration CSV, empty if the file does not exist."""
    path = Path(path)
    if not path.is_file():
        return {}
    with open(path, newline="", encoding="utf-8") as stream:
        return {row["parameter"].strip(): (row.get("note") or "").strip() for row in csv.DictReader(stream)}


def write_calibration_csv(path: Path, values: dict, notes: dict[str, str] | None = None) -> Path:
    """Write the ``parameter,value,note`` file read by ``read_calibration_csv``.

    Optional parameters are written only when they differ from their default.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    notes = notes or {}
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("parameter", "value", "note"))
        for name in ALL_PARAMETERS:
            if name in OPTIONAL_PARAMETERS and float(values.get(name, OPTIONAL_PARAMETERS[name])) == OPTIONAL_PARAMETERS[name]:
                continue
            writer.writerow((name, f"{float(values[name]):.10g}", notes.get(name, "")))
    return path


__all__ = ["DEFAULT_STEPS", "CalibrationFit", "fit_calibration", "read_calibration_notes", "write_calibration_csv"]
