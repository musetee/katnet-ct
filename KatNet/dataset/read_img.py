"""Image pixels and DICOM image-header parsing."""

import os
import logging

import numpy as np
import pydicom

from .read_proj import _naturally_sorted_file_names, read_projections


logger = logging.getLogger(__name__)


def _resolve_count_img(folder: str) -> int:
    return len([name for name in os.listdir(folder)])

def plot_gray_image_2d(
    image_2d: np.ndarray,
    title: str = "2D Gray Image",
    vmin: float | None = None,
    vmax: float | None = None,
    figsize: tuple[float, float] = (6, 6),
    save_path: str | None = None,
    show: bool = True,
):
    """Plot a 2D image using grayscale colormap.

    Parameters
    ----------
    image_2d : np.ndarray
        Input 2D image array.
    title : str
        Figure title.
    vmin, vmax : float | None
        Display window for imshow. If None, matplotlib auto scales.
    figsize : tuple[float, float]
        Figure size.
    save_path : str | None
        If provided, save figure to this path.
    show : bool
        Whether to display figure immediately.
    """
    import matplotlib.pyplot as plt

    image_2d = np.asarray(image_2d)
    if image_2d.ndim != 2:
        raise ValueError(f"image_2d must be 2D, got shape {image_2d.shape}")

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(image_2d, cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

class ImageDicomParser:
        Image_Position_Patient: np.ndarray
        Image_Orientation_Patient: np.ndarray
        Pixel_Spacing: np.ndarray
        Slice_Thickness: float
        Z_Pixel_Spacing: float
        Smallest_Image_Pixel_Value: int
        Largest_Image_Pixel_Value: int
        Window_Center: float
        Window_Width: float
        Rescale_Intercept: float
        Rescale_Slope: float
        Reconstruction_Target_Center: np.ndarray
        Table_Height: float
        recon_slices: int
        recon_rows: int
        recon_cols: int
        Manufacturer: str
        ManufacturerModelName: str
        pitch_factor_read_from_img_parser: float | None
        kernel: str | None
        table_feed_per_rotation: float | None
        ctdivol: float | None
        kVp: float | None
        manufacturer_model_name: str | None
        xray_tube_current: float | None
        rotation_direction: str | None
        revolution_time: float | None
        reconstruction_diameter: float | None
        exposure_time: float | None

def _validate_uniform_monotonic_z_positions(
    image_position_patient: np.ndarray,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> float:
    """Validate axial DICOM slice order and return the signed z spacing.

    Both increasing and decreasing slice order are accepted. Duplicate,
    non-monotonic, and irregularly spaced z positions are rejected.
    """
    positions = np.asarray(image_position_patient, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] < 3:
        raise ValueError(
            "ImagePositionPatient must have shape (number_of_slices, 3); "
            f"received {positions.shape}."
        )
    if positions.shape[0] < 2:
        raise ValueError(
            "At least two DICOM images are required to determine the z spacing."
        )

    z_positions = positions[:, 2]
    if not np.all(np.isfinite(z_positions)):
        bad_indices = np.flatnonzero(~np.isfinite(z_positions)).tolist()
        raise ValueError(
            "ImagePositionPatient contains non-finite z coordinates at slice "
            f"indices {bad_indices}."
        )

    z_differences = np.diff(z_positions)
    increasing = np.all(z_differences > 0.0)
    decreasing = np.all(z_differences < 0.0)
    if not (increasing or decreasing):
        bad_indices = np.flatnonzero(
            z_differences <= 0.0 if z_differences[0] > 0.0 else z_differences >= 0.0
        )
        details = [
            (
                int(index),
                float(z_positions[index]),
                float(z_positions[index + 1]),
            )
            for index in bad_indices[:10]
        ]
        raise ValueError(
            "DICOM image z positions are not strictly monotonic. "
            "The files are likely in the wrong slice order or contain duplicate "
            f"slices. Problematic (index, z[index], z[index+1]) values: {details}"
        )

    expected_spacing = float(np.median(z_differences))
    spacing_atol = max(float(atol), abs(expected_spacing) * float(rtol))
    regular = np.isclose(
        z_differences,
        expected_spacing,
        rtol=rtol,
        atol=spacing_atol,
    )
    if not np.all(regular):
        bad_indices = np.flatnonzero(~regular)
        details = [
            (
                int(index),
                float(z_positions[index]),
                float(z_positions[index + 1]),
                float(z_differences[index]),
            )
            for index in bad_indices[:10]
        ]
        logger.warning(
            "DICOM image z positions are not uniformly spaced. "
            f"Expected a signed interval near {expected_spacing:.9g}, but found "
            "irregular gaps. Problematic "
            f"(index, z[index], z[index+1], interval) values: {details}"
        )

    return expected_spacing


def extract_dicom_datahead_to_img_parser(data_headers: list[pydicom.dataset.Dataset], recon_slices: int, recon_rows: int, recon_cols: int) -> ImageDicomParser:
    Manufacturer = data_headers[0].Manufacturer if hasattr(data_headers[0], 'Manufacturer') else "Unknown"
    ManufacturerModelName = data_headers[0].ManufacturerModelName if hasattr(data_headers[0], 'ManufacturerModelName') else "Unknown"
    try:
        reconstruction_diameter = float(data_headers[0][0x00291026].value)  # ReconstructionDiameter
    except (ValueError, TypeError, KeyError):
        reconstruction_diameter = None

    Image_Position_Patient = np.array(
        [data_headers[i][0x00200032].value for i in range(len(data_headers))],
        dtype=np.float64,
    )  # ImagePositionPatient
    Z_Pixel_Spacing = _validate_uniform_monotonic_z_positions(
        Image_Position_Patient
    )
    Image_Orientation_Patient = data_headers[0][0x00200037].value  # ImageOrientationPatient
    Pixel_Spacing = data_headers[0][0x00280030].value  # PixelSpacing
    Slice_Thickness = data_headers[0][0x00180050].value  # SliceThickness
    Smallest_Image_Pixel_Value = data_headers[0][0x00280106].value  # SmallestImagePixelValue
    Largest_Image_Pixel_Value = data_headers[0][0x00280107].value  # LargestImagePixelValue
    Window_Center = data_headers[0][0x00281050].value  # WindowCenter
    Window_Width = data_headers[0][0x00281051].value  # WindowWidth
    Rescale_Intercept = data_headers[0].RescaleIntercept
    Rescale_Slope = data_headers[0].RescaleSlope
    Table_Height = data_headers[0][0x00181130].value
    kernel = data_headers[0][0x00181210].value if 0x00181210 in data_headers[0] else None
    pitch_factor_read_from_img_parser = data_headers[0][0x00189311].value if 0x00189311 in data_headers[0] else None
    table_feed_per_rotation = data_headers[0][0x00189310].value if 0x00189310 in data_headers[0] else None
    ctdivol = data_headers[0][0x00189345].value if 0x00189345 in data_headers[0] else None

    manufacturer_model_name = data_headers[0][0x00081090].value if 0x00081090 in data_headers[0] else None
    kVp = data_headers[0][0x00180060].value if 0x00180060 in data_headers[0] else None
    xray_tube_current = data_headers[0][0x00181151].value if 0x00181151 in data_headers[0] else None
    rotation_direction = data_headers[0][0x00181140].value if 0x00181140 in data_headers[0] else None
    revolution_time = data_headers[0][0x00189305].value if 0x00189305 in data_headers[0] else None
    exposure_time = data_headers[0][0x00181150].value if 0x00181150 in data_headers[0] else None
    logger.debug("======= Recon Image Volume Geometry =======")
    logger.debug("Reconstruction Diameter: %s", reconstruction_diameter)
    # print(f"Data Collection Center: {Data_Collection_Center}")
    try:
        Reconstruction_Target_Center = data_headers[0][0x00189318].value  # ReconstructionTargetCenter
        logger.debug("Reconstruction Target Center: %s", Reconstruction_Target_Center)
    except (ValueError, TypeError, KeyError):
        logger.debug("Reconstruction Target Center: Not available")
        Reconstruction_Target_Center = [0, 0, 0]

    logger.debug("Manufacturer: %s", Manufacturer)
    logger.debug("Manufacturer Model Name: %s", ManufacturerModelName)
    logger.debug("Reconstruction Slices: %s", recon_slices)
    logger.debug("Reconstruction Rows: %s", recon_rows)
    logger.debug("Reconstruction Columns: %s", recon_cols)
    logger.debug("Image Position (Patient) 0: %s", Image_Position_Patient[0])
    logger.debug("Image Position (Patient) -1: %s", Image_Position_Patient[-1])
    logger.debug("Image Orientation (Patient): %s", Image_Orientation_Patient)
    logger.debug("Table Height: %s", Table_Height)
    logger.debug("Pixel Spacing: %s", Pixel_Spacing)
    logger.debug("Slice Thickness: %s", Slice_Thickness)
    logger.debug("Z-spacing between slices: %s", Z_Pixel_Spacing)
    logger.debug("Smallest Image Pixel Value: %s", Smallest_Image_Pixel_Value)
    logger.debug("Largest Image Pixel Value: %s", Largest_Image_Pixel_Value)
    logger.debug("Window Center: %s", Window_Center)
    logger.debug("Window Width: %s", Window_Width)
    logger.debug("Rescale Intercept: %s", Rescale_Intercept)
    logger.debug("Rescale Slope: %s", Rescale_Slope)
    logger.debug("Read Pitch Factor: %s", pitch_factor_read_from_img_parser)
    logger.debug("Kernel: %s", kernel)
    logger.debug("Table Feed Per Rotation: %s", table_feed_per_rotation)
    logger.debug("CTDIvol: %s", ctdivol)
    logger.debug("kVp: %s", kVp)
    logger.debug("Manufacturer Model Name: %s", manufacturer_model_name)
    logger.debug("X-ray Tube Current: %s", xray_tube_current)
    logger.debug("Rotation Direction: %s", rotation_direction)
    logger.debug("Revolution Time: %s", revolution_time)
    logger.debug("Exposure Time: %s", exposure_time)
    logger.debug("============================================")
    ImageDicomParser.Manufacturer = Manufacturer
    ImageDicomParser.ManufacturerModelName = ManufacturerModelName
    ImageDicomParser.Image_Position_Patient = Image_Position_Patient
    ImageDicomParser.Image_Orientation_Patient = Image_Orientation_Patient
    ImageDicomParser.Pixel_Spacing = Pixel_Spacing
    ImageDicomParser.Slice_Thickness = Slice_Thickness
    ImageDicomParser.Z_Pixel_Spacing = Z_Pixel_Spacing
    ImageDicomParser.Smallest_Image_Pixel_Value = Smallest_Image_Pixel_Value
    ImageDicomParser.Largest_Image_Pixel_Value = Largest_Image_Pixel_Value
    ImageDicomParser.Window_Center = Window_Center
    ImageDicomParser.Window_Width = Window_Width
    ImageDicomParser.Rescale_Intercept = Rescale_Intercept
    ImageDicomParser.Rescale_Slope = Rescale_Slope
    ImageDicomParser.Reconstruction_Target_Center = Reconstruction_Target_Center
    ImageDicomParser.Table_Height = Table_Height
    ImageDicomParser.recon_slices = recon_slices
    ImageDicomParser.recon_rows = recon_rows
    ImageDicomParser.recon_cols = recon_cols
    ImageDicomParser.pitch_factor_read_from_img_parser = pitch_factor_read_from_img_parser
    ImageDicomParser.kernel = kernel
    ImageDicomParser.table_feed_per_rotation = table_feed_per_rotation
    ImageDicomParser.ctdivol = ctdivol
    ImageDicomParser.kVp = kVp
    ImageDicomParser.manufacturer_model_name = manufacturer_model_name
    ImageDicomParser.xray_tube_current = xray_tube_current
    ImageDicomParser.rotation_direction = rotation_direction
    ImageDicomParser.revolution_time = revolution_time
    ImageDicomParser.reconstruction_diameter = reconstruction_diameter
    ImageDicomParser.exposure_time = exposure_time
    
    return ImageDicomParser

def read_dicom_img(idx_proj_start, idx_proj_stop, path_dicom):
    indices = slice(idx_proj_start, idx_proj_stop)
    data_headers, ref_imgs = read_projections(path_dicom, indices, image_series=True)

    recon_slices = int(ref_imgs.shape[0])
    recon_rows = int(ref_imgs.shape[1])
    recon_cols = int(ref_imgs.shape[2])
    ImageDicomParser = extract_dicom_datahead_to_img_parser(data_headers, recon_slices, recon_rows, recon_cols) 
    return ref_imgs, ImageDicomParser


def read_dicom_img_geometry(idx_img_start, idx_img_stop, path_dicom):
    """Read image-series headers for reconstruction geometry without pixels."""
    indices = slice(idx_img_start, idx_img_stop)
    file_names = _naturally_sorted_file_names(path_dicom, dicom_only=True)
    if len(file_names) == 0:
        file_names = _naturally_sorted_file_names(path_dicom, dicom_only=False)
    file_names = file_names[indices]
    if not file_names:
        raise ValueError(f"No image DICOM files found in {path_dicom}")
    data_headers = [
        pydicom.dcmread(
            os.path.join(path_dicom, file_name),
            stop_before_pixels=True,
        )
        for file_name in file_names
    ]
    recon_slices = len(data_headers)
    # ``read_dicom_img`` reshapes each DICOM plane as (Columns, Rows) before
    # constructing this parser. Preserve that established parser convention;
    # KatNet.io later exposes volumes in standard (z, y, x) order.
    recon_rows = int(data_headers[0].Columns)
    recon_cols = int(data_headers[0].Rows)
    return extract_dicom_datahead_to_img_parser(
        data_headers,
        recon_slices,
        recon_rows,
        recon_cols,
    )


__all__ = [
    "ImageDicomParser",
    "extract_dicom_datahead_to_img_parser",
    "read_dicom_img",
    "read_dicom_img_geometry",
]
