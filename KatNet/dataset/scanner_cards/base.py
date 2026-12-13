"""Shared geometry operations and the scanner-card interface.

Cards describe validated scanner/data conventions, not universal vendor rules.
Numeric expressions intentionally preserve the original geometry builder.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import inspect
import math
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import NEUTRAL_CALIBRATION, GeometryCalibration, read_calibration_csv


@dataclass(frozen=True)
class GeometryContext:
    projections: Any
    images: Any
    reverse_projection_order: bool
    sod: float
    sdd: float
    pitch_per_turn: float
    angles_count: int
    lambda_0: Any
    delta_s: float
    gantry_begin_z: Any
    scanner_angles: np.ndarray
    scanner_z_positions: np.ndarray
    hu_factor: float
    detector_cols_center: float | None = None
    calibration: GeometryCalibration = NEUTRAL_CALIBRATION


@dataclass(frozen=True)
class DetectorGeometry:
    rows: int
    cols: int
    row_spacing: float
    col_spacing: float
    row_center: float
    col_center: float
    row_coords: np.ndarray
    col_coords: np.ndarray


@dataclass(frozen=True)
class ImageGridInput:
    slices: int
    rows: int
    cols: int
    xy_spacing: float
    z_spacing: float
    first_img_pos: np.ndarray
    first_img_z: Any
    last_img_z: Any


@dataclass(frozen=True)
class ImagePlacement:
    x_center: Any
    y_center: Any
    first_img_z: Any
    last_img_z: Any
    z_spacing: float
    hu_factor: float
    flip_x_direction: bool | None = None


def image_orientation_row_sign(image: Any) -> float:
    """Return +1 if DICOM image columns progress along +X_LPS, -1 if along -X_LPS."""
    row_cos = getattr(image, "row_direction_cosines", None)
    if row_cos is None:
        iop = getattr(image, "Image_Orientation_Patient", None)
        if iop is not None and len(iop) >= 3:
            row_cos = iop[:3]
    if row_cos is not None and len(row_cos) >= 1 and float(row_cos[0]) < 0.0:
        return -1.0
    return 1.0


def image_orientation_col_sign(image: Any) -> float:
    """Return +1 if DICOM image rows progress along +Y_LPS, -1 if along -Y_LPS."""
    col_cos = getattr(image, "col_direction_cosines", None)
    if col_cos is None:
        iop = getattr(image, "Image_Orientation_Patient", None)
        if iop is not None and len(iop) >= 6:
            col_cos = iop[3:6]
    if col_cos is not None and len(col_cos) >= 2 and float(col_cos[1]) < 0.0:
        return -1.0
    return 1.0


def _signed_lps_z_spacing(image: Any, first_lps_z: float, last_lps_z: float) -> float:
    """Return the signed DICOM LPS axial step z_ipp[k+1] - z_ipp[k]."""
    raw = float(image.Z_Pixel_Spacing)
    mag = abs(raw)
    if int(image.recon_slices) > 1 and float(last_lps_z) != float(first_lps_z):
        return math.copysign(mag, float(last_lps_z) - float(first_lps_z))
    return raw


@dataclass(frozen=True)
class ReconstructionGrid:
    xy_spacing: float
    z_spacing: float
    x_center: Any
    y_center: Any
    z_center: Any
    x_coord: np.ndarray
    y_coord: np.ndarray
    z_coord: np.ndarray
    flip_x_direction: bool
    flip_z_direction: bool
    hu_factor: float


class ScannerCard(ABC):
    """Stateless scanner policy; only convention-specific operations vary.

    Numeric coordinate corrections are not part of the card: they are read
    from ``calibration/<card_id>.csv`` next to the card's module (see
    ``calibration.py``) and passed in as ``context.calibration``.
    """

    card_id: str
    scanner_name: str
    manufacturers: tuple[str, ...]
    model_aliases: tuple[str, ...]
    version = "1"
    flip_x_for_negative_pitch = False
    # "projection": table feed from the projections' axial positions.
    # "image_header": TableFeedPerRotation of the vendor images, when present.
    table_feed_source = "projection"

    @property
    def calibration_file(self) -> Path:
        return Path(inspect.getfile(type(self))).resolve().parent / "calibration" / f"{self.card_id}.csv"

    def load_calibration(self) -> GeometryCalibration:
        return read_calibration_csv(self.calibration_file)

    def build_trajectory(self, context: GeometryContext) -> tuple[np.ndarray, np.ndarray]:
        """Default: uniformly sampled helix used by the Mayo profiles."""
        source_pos = context.delta_s * np.arange(context.angles_count, dtype=np.float32)
        gantry_movements = context.pitch_per_turn * source_pos.reshape(-1) / (2 * np.pi)
        return source_pos, gantry_movements

    def build_detector_coordinates(self, context: GeometryContext) -> DetectorGeometry:
        projection = context.projections
        calibration = context.calibration
        if context.detector_cols_center is None:
            col_center = float(projection.det_central_element[0]) + calibration.detector_col_offset
        else:
            col_center = float(context.detector_cols_center)
        row_center = float(projection.det_central_element[1]) + calibration.detector_row_offset
        rows = int(projection.nv)
        row_spacing = float(projection.dv)
        row_coords = row_spacing * (np.arange(rows) + 1 - row_center)
        cols = int(projection.nu)
        col_spacing = float(projection.du / projection.dsd)
        col_coords = col_spacing * (np.arange(cols) + 1 - col_center)
        col_coords = -col_coords[::-1]
        return DetectorGeometry(rows, cols, row_spacing, col_spacing,
                                row_center, col_center, row_coords, col_coords)

    @abstractmethod
    def image_placement(self, context: GeometryContext, grid: ImageGridInput) -> ImagePlacement:
        """Apply this profile's image origin, table height, and calibration."""

    def build_reconstruction_grid(self, context: GeometryContext) -> ReconstructionGrid:
        image = context.images
        first_pos = np.asarray(image.Image_Position_Patient[0], dtype=np.float32)
        first_img_z = first_pos[2]
        last_img_z = np.asarray(image.Image_Position_Patient[-1], dtype=np.float32)[2]
        # Default world axial step for patient-referenced z_D = +Z_LPS:
        # z_world(z_D) = z_begin + (z_D_src - z_D), so dz_world = -Delta Z_LPS.
        # Bore-fixed cards (e.g. Siemens FFS with z_D = -Z_LPS) negate
        # first_img_z, last_img_z, and z_spacing consistently inside image_placement.
        lps_z_spacing = _signed_lps_z_spacing(image, float(first_img_z), float(last_img_z))
        z_spacing = -lps_z_spacing
        grid = ImageGridInput(
            slices=image.recon_slices, rows=image.recon_rows, cols=image.recon_cols,
            xy_spacing=float(image.Pixel_Spacing[0]), z_spacing=z_spacing,
            first_img_pos=first_pos,
            first_img_z=first_img_z,
            last_img_z=last_img_z,
        )
        placement = self.image_placement(context, grid)
        first_difference = context.projections.z_positions[0] - placement.first_img_z
        last_difference = context.projections.z_positions[-1] - placement.last_img_z
        if context.reverse_projection_order:
            half_object_length = placement.z_spacing * (grid.slices / 2 - 1)
            z_center = last_difference - half_object_length
        else:
            half_object_length = placement.z_spacing * (grid.slices / 2)
            z_center = first_difference + half_object_length

        # The index offsets come from the per-case calibration. With the aligned
        # z_center above, delta_x = delta_y = delta_z = 0 places voxel (0, 0, 0)
        # exactly at the DICOM ImagePositionPatient centre of slice 0, pixel (0, 0).
        calibration = context.calibration
        x_coord = ((np.arange(grid.cols, dtype=np.float32) - (grid.cols - calibration.x_index_offset) / 2)
                   * grid.xy_spacing + placement.x_center)
        y_coord = ((np.arange(grid.rows, dtype=np.float32) - (grid.rows - calibration.y_index_offset) / 2)
                   * grid.xy_spacing + placement.y_center)
        z_coord = ((np.arange(grid.slices, dtype=np.float32) - (grid.slices - calibration.z_index_offset) / 2)
                   * placement.z_spacing + z_center + context.gantry_begin_z)
        row_flip = image_orientation_row_sign(image) < 0.0
        if placement.flip_x_direction is not None:
            base_flip_x = bool(placement.flip_x_direction)
        else:
            base_flip_x = bool(self.flip_x_for_negative_pitch and context.pitch_per_turn < 0)
        flip_x_direction = bool(base_flip_x ^ row_flip)
        flip_z_direction = bool(placement.z_spacing < 0.0)
        return ReconstructionGrid(
            grid.xy_spacing, placement.z_spacing,
            placement.x_center, placement.y_center, z_center,
            x_coord, y_coord, z_coord,
            flip_x_direction,
            flip_z_direction, placement.hu_factor,
        )
