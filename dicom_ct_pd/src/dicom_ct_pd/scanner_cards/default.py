"""Generic DICOM-CT-PD conventions for scanners without a dedicated card."""

from .base import (
    GeometryContext,
    ImageGridInput,
    ImagePlacement,
    ScannerCard,
    image_orientation_col_sign,
    image_orientation_row_sign,
)


class DefaultDicomCtPdCard(ScannerCard):
    """Header-only profile: no scanner-specific offsets or calibration.

    Uses a uniform helix, the detector centre from ``DetectorCentralElement``,
    the image grid from ``ImagePositionPatient``, and the HU factor from the
    projection headers. It is selected when no registered card matches the
    manufacturer, and is not validated for any particular scanner.
    """

    card_id = "default_dicom_ct_pd"
    scanner_name = "Generic DICOM-CT-PD scanner"
    manufacturers = ()
    model_aliases = ()

    def image_placement(self, context: GeometryContext, grid: ImageGridInput) -> ImagePlacement:
        row_sign = image_orientation_row_sign(context.images)
        col_sign = image_orientation_col_sign(context.images)
        x_center = float(grid.first_img_pos[0] + row_sign * grid.cols * grid.xy_spacing / 2)
        y_center = float(grid.first_img_pos[1] + col_sign * grid.rows * grid.xy_spacing / 2)
        return ImagePlacement(
            x_center,
            y_center,
            grid.first_img_z,
            grid.last_img_z,
            grid.z_spacing,
            context.hu_factor,
            flip_x_direction=False,
        )
