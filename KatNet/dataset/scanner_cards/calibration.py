"""Coordinate calibration of a scanner card, read from one CSV per card.

The file ``calibration/<card_id>.csv`` next to the card's module applies to every
scan reconstructed with that card. It has one row per parameter
(``parameter,value,note``):

``detector_col_offset``, ``detector_row_offset``
    Added to the header ``DetectorCentralElement`` (columns, rows). 0 keeps the
    header centre. Cards with measured coordinate tables shift the table by
    the same number of columns or rows.
``x_index_offset``, ``y_index_offset``, ``z_index_offset``
    Voxel grid convention ``coord = (i - (n - offset) / 2) * spacing + centre``.
    With ``centre = first_img_pos + n * spacing / 2`` where DICOM
    ``ImagePositionPatient`` (0020,0032) is the centre of pixel ``(0, 0)`` and
    slice ``0``, ``coord[0] = first_img_pos + (offset / 2) * spacing``:
    ``0`` is the neutral DICOM-header-exact alignment along all three axes
    ``(x, y, z)``, and each step of ``1`` moves the grid by half a voxel.
``table_feed_scale`` (optional, default 1)
    Scales the table travel of the projections (their axial positions about
    the middle of the scan, and the pitch derived from them). It applies on
    top of the card's ``table_feed_source``: for cards that take the feed from
    the image header, 1 keeps the header feed.
"""

import csv
from dataclasses import dataclass
from pathlib import Path


PARAMETERS = (
    "detector_col_offset", "detector_row_offset",
    "x_index_offset", "y_index_offset", "z_index_offset",
)
# May be left out of the CSV; then they keep these values.
OPTIONAL_PARAMETERS = {"table_feed_scale": 1.0}
ALL_PARAMETERS = PARAMETERS + tuple(OPTIONAL_PARAMETERS)


@dataclass(frozen=True)
class GeometryCalibration:
    detector_col_offset: float = 0.0
    detector_row_offset: float = 0.0
    x_index_offset: float = 0.0
    y_index_offset: float = 0.0
    z_index_offset: float = 0.0
    table_feed_scale: float = 1.0
    source: str = ""


NEUTRAL_CALIBRATION = GeometryCalibration(source="neutral")
_cache: dict[tuple[str, int], GeometryCalibration] = {}


def read_calibration_csv(path: Path) -> GeometryCalibration:
    """Read a ``parameter,value,note`` file; every required parameter must appear once."""
    path = Path(path)
    key = (str(path.resolve()), path.stat().st_mtime_ns)
    if key in _cache:
        return _cache[key]
    values = {}
    with open(path, newline="", encoding="utf-8") as stream:
        for line, row in enumerate(csv.DictReader(stream), start=2):
            name = (row.get("parameter") or "").strip()
            if name not in ALL_PARAMETERS:
                raise ValueError(f"{path}, line {line}: unknown parameter {name!r}; "
                                 f"expected {', '.join(ALL_PARAMETERS)}")
            if name in values:
                raise ValueError(f"{path}, line {line}: {name} is given twice")
            try:
                values[name] = float(row["value"])
            except (TypeError, ValueError):
                raise ValueError(f"{path}, line {line}: {name}={row.get('value')!r} is not a number") from None
    missing = [name for name in PARAMETERS if name not in values]
    if missing:
        raise ValueError(f"{path}: missing parameter(s) {', '.join(missing)}")
    _cache[key] = GeometryCalibration(**values, source=str(path))
    return _cache[key]


__all__ = ["ALL_PARAMETERS", "GeometryCalibration", "NEUTRAL_CALIBRATION", "OPTIONAL_PARAMETERS", "PARAMETERS",
           "read_calibration_csv"]
