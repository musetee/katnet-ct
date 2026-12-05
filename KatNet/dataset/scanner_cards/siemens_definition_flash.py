"""Siemens Definition Flash conventions calibrated for the Mayo data."""

import logging

from .base import GeometryContext, ImageGridInput, ImagePlacement, ScannerCard


logger = logging.getLogger(__name__)


class SiemensDefinitionFlashCard(ScannerCard):
    card_id = "siemens_definition_flash_mayo"
    scanner_name = "Siemens Somatom Definition Flash"
    manufacturers = ("SIEMENS",)
    model_aliases = ("Somatom Definition Flash", "Siemens Somatom Definition Flash", "Definition Flash")
    flip_x_for_negative_pitch = True
    # The vendor images use a feed about 0.15 % larger than the projection positions.
    table_feed_source = "image_header"

    def image_placement(self, context: GeometryContext, grid: ImageGridInput) -> ImagePlacement:
        first_img_z, last_img_z = grid.first_img_z, grid.last_img_z
        if context.pitch_per_turn > 0:
            logger.warning("normal case for siemens mayo data.")
            first_img_z = -first_img_z
            last_img_z = -last_img_z
        else:  # Existing negative-pitch handling, including C095 and C246.
            logger.warning("special case for siemens mayo data, c095 or c246.")
        x_center = float(grid.first_img_pos[0] + grid.rows * grid.xy_spacing / 2)
        y_center = float(grid.first_img_pos[1] + grid.rows * grid.xy_spacing / 2) + context.images.Table_Height
        return ImagePlacement(x_center, y_center, first_img_z, last_img_z,
                              grid.z_spacing, context.hu_factor)
