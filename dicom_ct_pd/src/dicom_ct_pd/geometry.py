"""Build Katsevich reconstruction geometry from projection and image metadata."""

import logging

import numpy as np

from .scanner_cards import select_scanner_card
from .scanner_cards.base import GeometryContext
from .scanner_cards.calibration import ALL_PARAMETERS, GeometryCalibration

logger = logging.getLogger(__name__)


class _ScaledTableFeed:
    """Projection parser whose table positions are scaled about their midpoint.

    Scaling about the middle of the scan keeps the scale nearly independent of
    ``z_index_offset``. Everything else is read from the wrapped parser, which
    is not modified.
    """

    def __init__(self, parser, scale: float):
        self._parser = parser
        z_positions = np.asarray(parser.z_positions, dtype=np.float64)
        middle = 0.5 * (z_positions[0] + z_positions[-1])
        self.z_positions = middle + scale * (z_positions - middle)
        self.pitch = float(parser.pitch) * scale

    def __getattr__(self, name):
        return getattr(self._parser, name)


def _table_feed_scale(card, proj_parser, img_parser, calibration: GeometryCalibration) -> float:
    """Scale from the projections' table feed to the one used for reconstruction.

    For cards whose ``table_feed_source`` is ``"image_header"`` this is the
    image TableFeedPerRotation over the projection feed of this scan; the
    calibration's ``table_feed_scale`` multiplies it.
    """
    scale = calibration.table_feed_scale
    if card.table_feed_source != "image_header":
        return scale
    header_feed = getattr(img_parser, "table_feed_per_rotation", None)
    if header_feed is None or not float(header_feed) > 0:
        logger.warning("No TableFeedPerRotation in the image header; using the table feed of the projections")
        return scale
    projection_feed = abs(float(proj_parser.pitch))
    logger.info("Table feed from the image header: %g mm/rotation (projections: %g, ratio %.6f)",
                float(header_feed), projection_feed, float(header_feed) / projection_feed)
    return scale * float(header_feed) / projection_feed


def build_geometry_dict(proj_parser, img_parser, if_reverse_projection_order: bool = True,
                        detector_cols_center: float | None = None,
                        calibration: GeometryCalibration | None = None) -> dict:
    """Build the geometry of one scan with the calibration CSV of its scanner card.

    ``calibration`` replaces the card's CSV, e.g. to test other offsets, and
    ``detector_cols_center`` replaces the calibrated detector column centre.
    """
    detector_mode = "curve"
    manufacturer = str(proj_parser.Manufacturer).upper()
    ManufacturerModelName = str(img_parser.ManufacturerModelName) if hasattr(img_parser, 'ManufacturerModelName') else "Unknown"
    
    card = select_scanner_card(manufacturer, ManufacturerModelName)
    scanner = card.scanner_name
    if calibration is None:
        calibration = card.load_calibration()
    logger.info("Geometry calibration for %s from %s: %s", card.card_id, calibration.source,
                ", ".join(f"{name}={getattr(calibration, name):g}" for name in ALL_PARAMETERS))
    table_feed_scale = _table_feed_scale(card, proj_parser, img_parser, calibration)
    if table_feed_scale != 1.0:
        proj_parser = _ScaledTableFeed(proj_parser, table_feed_scale)

    hu_factor = float(proj_parser.hu_factor)
    ## ================ build the gantry system rotation and table feed ==================
    sod = float(proj_parser.dso)
    sdd = float(proj_parser.dsd)
    angles_count = int(len(proj_parser.angles))
    pitch_per_turn_orig = float(proj_parser.pitch)
    
    projections_per_2pi = int(abs(proj_parser.rotview))
    projection_downsample_factor = int(getattr(proj_parser, "projection_downsample_factor", 1))

    raw_angles = np.asarray(proj_parser.angles, dtype=np.float64)
    raw_z = np.asarray(proj_parser.z_positions, dtype=np.float64)
    if if_reverse_projection_order:
        lambda_0 = np.remainder(float(raw_angles[-1] - 0.5 * np.pi), 2 * np.pi)
        scanner_z_positions = -raw_z[::-1]
        scanner_angles = raw_angles[::-1]
    else:
        lambda_0 = np.remainder(float(raw_angles[0] - 0.5 * np.pi), 2 * np.pi)
        scanner_z_positions = -raw_z
        scanner_angles = raw_angles
    if angles_count > 1 and float(scanner_angles[-1] - scanner_angles[0]) != 0.0:
        step_sign = 1.0 if float(scanner_angles[-1] - scanner_angles[0]) > 0.0 else -1.0
    else:
        step_sign = 1.0 if if_reverse_projection_order else -1.0
    delta_s = step_sign * (2 * np.pi / projections_per_2pi)
    scanner_z_positions = scanner_z_positions - scanner_z_positions[0]
    scanner_angles = scanner_angles - scanner_angles[0]

    gantry_begin_z = lambda_0 * pitch_per_turn_orig / (2 * np.pi)
    context = GeometryContext(
        projections=proj_parser, images=img_parser,
        reverse_projection_order=if_reverse_projection_order,
        sod=sod, sdd=sdd, pitch_per_turn=pitch_per_turn_orig,
        angles_count=angles_count, lambda_0=lambda_0, delta_s=delta_s,
        gantry_begin_z=gantry_begin_z, scanner_angles=scanner_angles,
        scanner_z_positions=scanner_z_positions, hu_factor=hu_factor,
        detector_cols_center=detector_cols_center, calibration=calibration,
    )
    source_pos, gantry_movements = card.build_trajectory(context)
    
    ## ================ build the detector coordinates ==================
    detector = card.build_detector_coordinates(context)
    detector_rows_center = detector.row_center
    detector_cols_center = detector.col_center
    detector_rows, detector_cols = detector.rows, detector.cols
    detector_psize_w, detector_psize_u = detector.row_spacing, detector.col_spacing
    row_coords, col_coords = detector.row_coords, detector.col_coords

    pitch_factor = pitch_per_turn_orig / (detector_rows * detector_psize_w)
    pitch_factor_calibrated = pitch_factor * sdd/sod
    pitch_factor_read_from_img_parser = img_parser.pitch_factor_read_from_img_parser
    pitch_factor_read_from_proj_parser = proj_parser.pitch_factor_read_from_proj_parser

    cone_beam_angle = np.arctan((detector_rows * detector_psize_w / 2) / sdd)
    
    cf1_col_coords = col_coords + 0.5 * detector_psize_u
    cf1_row_coords = row_coords

    ## ================== calculate the reconstruction center and build reconstruction coordiantes ==================
    grid = card.build_reconstruction_grid(context)
    recon_cols = img_parser.recon_cols
    phantom_voxel_size_xy, phantom_voxel_size_z = grid.xy_spacing, grid.z_spacing
    x_center, y_center, z_center = grid.x_center, grid.y_center, grid.z_center
    x_coord, y_coord, z_coord = grid.x_coord, grid.y_coord, grid.z_coord
    flip_x_direction, flip_z_direction = grid.flip_x_direction, grid.flip_z_direction
    hu_factor = grid.hu_factor
    # flip_z_direction records a decreasing z grid; the Katsevich module does not need it

    ## ================== create the reconstruction mapping parameters ==================
    FOV_R = abs(recon_cols * phantom_voxel_size_xy / 2)
    alpha_m_original = np.arcsin(FOV_R/sod) # although recommended by paper, this is too large and causes helical artifacts
    M_original = int(0.5 * detector_rows * (1 + (np.pi / 2 + alpha_m_original) * np.tan(alpha_m_original)))

    alpha_m = detector_psize_u * detector_cols / 2 if detector_mode == "curve" else np.arctan((detector_cols * detector_psize_u / 2) / sdd)
    M = int(0.5 * detector_rows * (1 + (np.pi / 2 + alpha_m) * np.tan(alpha_m)))
    psi_list = np.linspace(-np.pi / 2 - alpha_m, np.pi / 2 + alpha_m, 2*M+1) * (1 if pitch_per_turn_orig>=0 else -1)
    # pdb.set_trace()

    geometry_dict = {
        "manufacturer": manufacturer,
        "ManufacturerModelName": ManufacturerModelName,
        "scanner": scanner,
        "calibration": calibration,
        "detector_mode": detector_mode,
        "detector_rows": np.int32(detector_rows),
        "detector_cols": np.int32(detector_cols),
        "detector_psize_u": np.float32(detector_psize_u),
        "detector_psize_w": np.float32(detector_psize_w),
        "detector_rows_center": np.float32(detector_rows_center),
        "detector_cols_center": np.float32(detector_cols_center),
        "col_coords": col_coords.astype(np.float32),
        "row_coords": row_coords.astype(np.float32),
        "cf1_col_coords": cf1_col_coords.astype(np.float32),
        "cf1_row_coords": cf1_row_coords.astype(np.float32),
        "cone_beam_angle": np.float32(cone_beam_angle),
        "total_projs": np.int32(angles_count),
        "angles_count": np.int32(angles_count),
        "projections_per_2pi": np.int32(projections_per_2pi),
        "projection_downsample_factor": np.int32(projection_downsample_factor),
        "sod": np.float32(sod),
        "sdd": np.float32(sdd),
        "lambda_0": np.float32(lambda_0),
        "delta_s": np.float32(delta_s),
        "pitch_per_turn_orig": np.float32(pitch_per_turn_orig),
        "pitch_factor": np.float32(pitch_factor),
        "pitch_factor_calibrated": np.float32(pitch_factor_calibrated),
        "pitch_factor_read_from_img_parser": np.float32(pitch_factor_read_from_img_parser),
        "pitch_factor_read_from_proj_parser": np.float32(pitch_factor_read_from_proj_parser),
        "gantry_begin_z": np.float32(gantry_begin_z),
        "gantry_movements": gantry_movements.astype(np.float32),
        "source_pos": source_pos.astype(np.float32),
        "psi_list": psi_list.astype(np.float32),
        "td_smoothing": np.float32(0.6),
        "hu_factor": np.float32(hu_factor),
        "phantom_voxel_size_xy": phantom_voxel_size_xy,
        "phantom_voxel_size_z": phantom_voxel_size_z,
        "x_center": x_center,
        "y_center": y_center,
        "z_center": z_center,
        "x_coord": x_coord,
        "y_coord": y_coord,
        "z_coord": z_coord,
        "flip_x_direction": flip_x_direction,
        "flip_z_direction": flip_z_direction,
        "alpha_m": np.float32(alpha_m),
    }

    logger.debug("======= Build Reconstruction Geometry =======")
    for key in geometry_dict.keys():
        value = geometry_dict[key]
        try:  # scalar
            logger.debug("%s: %s", key, value.item())
        except (AttributeError):
            logger.debug("%s: %s", key, value)
        except (TypeError, ValueError):
            logger.debug(
                "%s: %s ... %s (shape=%s)",
                key,
                value[:3],
                value[-3:],
                value.shape,
            )
    # pdb.set_trace()
    return geometry_dict


__all__ = ["build_geometry_dict"]
