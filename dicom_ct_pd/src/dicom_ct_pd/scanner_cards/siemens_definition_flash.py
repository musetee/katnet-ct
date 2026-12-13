"""Siemens Definition Flash conventions calibrated for the Mayo data."""

import logging

from .base import (
    GeometryContext,
    ImageGridInput,
    ImagePlacement,
    ScannerCard,
    image_orientation_col_sign,
    image_orientation_row_sign,
)


logger = logging.getLogger(__name__)


class SiemensDefinitionFlashCard(ScannerCard):
    card_id = "siemens_definition_flash_mayo"
    scanner_name = "Siemens Somatom Definition Flash"
    manufacturers = ("SIEMENS",)
    model_aliases = ("Somatom Definition Flash", "Siemens Somatom Definition Flash", "Definition Flash")
    # The vendor images use a feed about 0.15 % larger than the projection positions.
    table_feed_source = "image_header"

    def image_placement(self, context: GeometryContext, grid: ImageGridInput) -> ImagePlacement:
        # Siemens DICOM-CT-PD exports bore-fixed coordinates, so the mapping
        # between DICOM LPS (X_LPS, Z_LPS) and DICOM-CT-PD (x_D, z_D) depends on
        # (0018,5100) PatientPosition, NOT on helical pitch sign P:
        #   - FFS: z_D = -Z_LPS (s_z = -1), base flip_x = False (e.g. Mayo C002)
        #   - HFS: z_D = +Z_LPS (s_z = +1), base flip_x = True  (e.g. Mayo C095/C246)
        raw_pos = getattr(context.images, "Patient_Position", None)
        patient_pos = str(raw_pos).strip().upper() if raw_pos is not None and str(raw_pos).strip() else None

        if patient_pos in {"FFS", "FFP"}:
            s_z = -1.0
            base_flip_x = patient_pos == "FFP"
            if patient_pos == "FFP":
                logger.warning("Siemens prone PatientPosition=%s is not clinically calibrated.", patient_pos)
        elif patient_pos in {"HFS", "HFP"}:
            s_z = 1.0
            base_flip_x = patient_pos == "HFS"
            if patient_pos == "HFP":
                logger.warning("Siemens prone PatientPosition=%s is not clinically calibrated.", patient_pos)
        else:
            logger.warning(
                "PatientPosition (0018,5100) is absent/unrecognized (%r) for Siemens scan; "
                "falling back to legacy pitch-sign orientation inference.",
                raw_pos,
            )
            s_z = -1.0 if context.pitch_per_turn > 0 else 1.0
            base_flip_x = context.pitch_per_turn < 0

        first_img_z = s_z * grid.first_img_z
        last_img_z = s_z * grid.last_img_z
        z_spacing = s_z * grid.z_spacing
        row_sign = image_orientation_row_sign(context.images)
        col_sign = image_orientation_col_sign(context.images)
        x_center = float(grid.first_img_pos[0] + row_sign * grid.rows * grid.xy_spacing / 2)
        y_center = float(grid.first_img_pos[1] + col_sign * grid.rows * grid.xy_spacing / 2) + context.images.Table_Height
        return ImagePlacement(
            x_center,
            y_center,
            first_img_z,
            last_img_z,
            z_spacing,
            context.hu_factor,
            flip_x_direction=base_flip_x,
        )
