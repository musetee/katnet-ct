"""GE Discovery CT750 HD conventions calibrated for the Mayo data."""

from .base import (
    GeometryContext,
    ImageGridInput,
    ImagePlacement,
    ScannerCard,
    image_orientation_col_sign,
    image_orientation_row_sign,
)


class GEDiscoveryCT750Card(ScannerCard):
    card_id = "ge_discovery_ct750_mayo"
    scanner_name = "GE Discovery CT750 HD"
    manufacturers = ("GE",)
    model_aliases = ("Discovery CT750 HD", "GE Discovery CT750 HD")
    # The projection positions span a few views more than the nominal feed
    # (13-23 views depending on rotation time); the vendor images use the nominal one.
    table_feed_source = "image_header"

    def image_placement(self, context: GeometryContext, grid: ImageGridInput) -> ImagePlacement:
        # GE DICOM-CT-PD exports patient-referenced z_D = +Z_LPS (s_z = +1,
        # base flip_x = False), independent of scan travel direction sign(P).
        # Table height is already calibrated for these GE data. Retain the
        # historical rows/columns convention, including non-square grids.
        row_sign = image_orientation_row_sign(context.images)
        col_sign = image_orientation_col_sign(context.images)
        x_center = float(grid.first_img_pos[0] + row_sign * grid.rows * grid.xy_spacing / 2)
        y_center = float(grid.first_img_pos[1] + col_sign * grid.cols * grid.xy_spacing / 2)
        return ImagePlacement(
            x_center,
            y_center,
            grid.first_img_z,
            grid.last_img_z,
            grid.z_spacing,
            context.hu_factor,
            flip_x_direction=False,
        )
