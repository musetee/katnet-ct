"""Shared projection loading and geometry construction for reconstructions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Sequence
import logging
import math
import os
from datetime import datetime
import numpy as np


logger = logging.getLogger(__name__)


def hu_calibration_settings(args: object) -> dict:
    """Validate and resolve automatic, manual, or disabled HU calibration."""
    manual = getattr(args, "manual_calibration", False)
    disabled = getattr(args, "no_hu_calibration", False)
    if not isinstance(manual, bool):
        raise ValueError("manual_calibration must be true or false")
    if not isinstance(disabled, bool):
        raise ValueError("no_hu_calibration must be true or false")

    a = getattr(args, "a", None)
    b = getattr(args, "b", None)
    if manual:
        if a is None or b is None:
            raise ValueError(
                "manual_calibration=true requires finite numeric a and b values"
            )
        if isinstance(a, bool) or isinstance(b, bool):
            raise ValueError("Manual HU calibration a and b must be numeric")
        try:
            a = float(a)
            b = float(b)
        except (TypeError, ValueError) as exc:
            raise ValueError("Manual HU calibration a and b must be numeric") from exc
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("Manual HU calibration a and b must be finite")
        return {"method": "manual-linear", "a": a, "b": b}

    if a is not None or b is not None:
        raise ValueError(
            "Manual HU calibration a and b were provided, but manual_calibration is false"
        )
    return {"method": "none" if disabled else "hu-factor"}


def apply_reconstruction_hu_calibration(
    volume,
    geometry: object,
    args: object,
):
    """Apply the calibration selected by ``args`` to a NumPy array or tensor."""
    calibration_info = hu_calibration_settings(args)
    method = calibration_info["method"]
    if method == "manual-linear":
        volume = calibration_info["a"] * volume + calibration_info["b"]
    elif method == "hu-factor":
        configured_factor = getattr(args, "hu_factor", None)
        hu_factor = float(
            configured_factor
            if configured_factor is not None
            else getattr(geometry, "hu_factor")
        )
        if not math.isfinite(hu_factor) or hu_factor == 0.0:
            raise ValueError("HU factor must be finite and non-zero")
        volume = 1000.0 * (volume - hu_factor) / hu_factor
        calibration_info["hu_factor"] = hu_factor
    return volume, calibration_info

def _read_dicom_hu(path: str | Path) -> np.ndarray:
    import pydicom

    ds = pydicom.dcmread(str(path))
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return ds.pixel_array.astype(np.float32) * slope + intercept


def save_tiff(path: Path, array: np.ndarray) -> None:
    """Save a 2-D image or 3-D volume as single-channel float32 TIFF data."""
    try:
        import tifffile
    except ImportError as exc:
        raise ImportError("tifffile is required to save TIFF output") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(array, dtype=np.float32)
    if data.ndim not in {2, 3}:
        raise ValueError(f"TIFF output must be 2-D or 3-D, got shape {data.shape}")
    # tifffile otherwise interprets a leading dimension of length 3 or 4 as
    # RGB/RGBA samples. Explicit MINISBLACK metadata keeps it as grayscale Z.
    axes = "YX" if data.ndim == 2 else "ZYX"
    tifffile.imwrite(
        path,
        data,
        photometric="minisblack",
        metadata={"axes": axes},
    )


def save_tiff_slices(directory: Path, volume: np.ndarray) -> None:
    """Save every volume plane as an individual single-channel float32 TIFF."""
    data = np.asarray(volume)
    if data.ndim != 3:
        raise ValueError(f"Expected a (z, y, x) volume, got shape {data.shape}")
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(data.shape[0]):
        save_tiff(directory / f"slice_{index:04d}.tiff", data[index])


def load_tiff_volume(path: str | Path) -> np.ndarray:
    """Read a 2-D image or 3-D TIFF stack as a ``(z, y, x)`` float32 volume."""
    try:
        import tifffile
    except ImportError as exc:
        raise ImportError("tifffile is required to read TIFF input") from exc
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"TIFF file does not exist: {path}")
    if path.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError(f"Expected a .tif or .tiff file: {path}")
    volume = np.asarray(tifffile.imread(path), dtype=np.float32)
    if volume.ndim == 2:
        volume = volume[np.newaxis, ...]
    if volume.ndim != 3:
        raise ValueError(f"TIFF must contain a 2-D image or 3-D stack, got shape {volume.shape}")
    if not np.all(np.isfinite(volume)):
        raise ValueError(f"TIFF contains NaN or infinite values: {path}")
    return np.ascontiguousarray(volume)


def load_image_volume(path: str | Path) -> np.ndarray:
    """Load a target volume from a DICOM directory or one TIFF file/stack.

    The returned array always has ``(z, y, x)`` order and ``float32`` values.
    TIFF data is treated as already calibrated image data; DICOM rescale slope
    and intercept are applied by the existing image-series reader.
    """
    source = Path(path)
    if source.is_file():
        return load_tiff_volume(source)
    if not source.exists():
        raise FileNotFoundError(f"Image target does not exist: {source}")
    if not source.is_dir():
        raise ValueError(f"Image target must be a DICOM folder or TIFF file: {source}")

    from .dataset.read_proj import _naturally_sorted_file_names

    file_names = _naturally_sorted_file_names(str(source), dicom_only=True)
    if not file_names:
        # Some reconstructed DICOM series use extensionless slice files.
        file_names = _naturally_sorted_file_names(str(source), dicom_only=False)
    if not file_names:
        raise ValueError(f"No image DICOM files found in {source}")
    slices = [_read_dicom_hu(source / name) for name in file_names]
    first_shape = slices[0].shape
    inconsistent = [
        (name, image.shape)
        for name, image in zip(file_names, slices)
        if image.shape != first_shape
    ]
    if inconsistent:
        raise ValueError(
            f"DICOM target slices in {source} have inconsistent shapes: "
            f"{inconsistent[:10]}"
        )
    volume = np.ascontiguousarray(np.stack(slices, axis=0), dtype=np.float32)
    if not np.all(np.isfinite(volume)):
        raise ValueError(f"DICOM image target contains NaN or infinite values: {source}")
    return volume


@dataclass
class LoadedReconstructionScan:
    sinogram: np.ndarray
    volume_shape: tuple[int, int, int]
    geometry: SimpleNamespace
    proj_parser: object
    img_parser: object
    reference_images: Optional[np.ndarray]


def _manual_image_parser(
    *,
    image_shape: Sequence[int],
    image_position_first: Sequence[float],
    image_position_last: Sequence[float],
    z_pixel_spacing: float,
    table_height: float,
    reconstruction_target_center: Sequence[float],
    pixel_spacing: Sequence[float],
) -> SimpleNamespace:
    shape = tuple(int(value) for value in image_shape)
    if len(shape) != 3 or any(value <= 0 for value in shape):
        raise ValueError("image_shape must contain positive Z, Y, and X sizes")
    first = np.asarray(image_position_first, dtype=np.float32)
    last = np.asarray(image_position_last, dtype=np.float32)
    target = np.asarray(reconstruction_target_center, dtype=np.float32)
    spacing = np.asarray(pixel_spacing, dtype=np.float32)
    if first.shape != (3,) or last.shape != (3,) or target.shape != (3,):
        raise ValueError("Image positions and reconstruction target center need three values")
    if spacing.shape != (2,) or np.any(spacing <= 0):
        raise ValueError("Pixel spacing needs two positive values")
    if float(z_pixel_spacing) == 0.0:
        raise ValueError("Z pixel spacing must be non-zero")
    return SimpleNamespace(
        Image_Position_Patient=np.stack((first, last)),
        Image_Orientation_Patient=np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64),
        Patient_Position=None,
        patient_position=None,
        row_direction_cosines=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        col_direction_cosines=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        slice_normal_cosines=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        Z_Pixel_Spacing=float(z_pixel_spacing),
        Table_Height=float(table_height),
        Reconstruction_Target_Center=target,
        Pixel_Spacing=spacing,
        recon_slices=shape[0],
        recon_rows=shape[1],
        recon_cols=shape[2],
        pitch_factor_read_from_img_parser=None,
    )


def load_reconstruction_scan(
    proj_folder: str,
    *,
    img_folder: Optional[str] = None,
    read_img_number: Optional[int] = None,
    load_reference_images: bool = True,
    reverse_projection_order: bool = False,
    projection_downsample_factor: int = 1,
    image_shape: Optional[Sequence[int]] = None,
    image_position_first: Optional[Sequence[float]] = None,
    image_position_last: Optional[Sequence[float]] = None,
    z_pixel_spacing: Optional[float] = None,
    table_height: Optional[float] = None,
    reconstruction_target_center: Optional[Sequence[float]] = None,
    pixel_spacing: Optional[Sequence[float]] = None,
    detector_cols_center: Optional[float] = None,
) -> LoadedReconstructionScan:
    """Load projection data and build one consistently oriented geometry.

    ``detector_cols_center`` replaces the scanner card's detector column centre,
    for example with a value from ``KatNet.calibration.learn_detector_cols_center``.
    """
    from .dataset.geometry import build_geometry_dict
    from .dataset.read_img import (
        _resolve_count_img,
        read_dicom_img,
        read_dicom_img_geometry,
    )
    from .dataset.read_proj import _resolve_count, read_dicom




    reference_images = None
    if img_folder is not None:
        image_path = Path(img_folder)
        image_count = _resolve_count_img(str(image_path)) if read_img_number is None else read_img_number
        if image_count <= 0:
            raise ValueError(f"No image DICOM files found in {image_path}")
        if load_reference_images:
            reference_images, img_parser = read_dicom_img(
                0, image_count, str(image_path)
            )
            # Common reconstruction convention: (z, y, x).
            reference_images = np.ascontiguousarray(
                np.transpose(reference_images, (0, 2, 1)),
                dtype=np.float32,
            )
            volume_shape = tuple(int(value) for value in reference_images.shape)
            logger.info("Loaded image and geometry from %s: %s", image_path, img_parser)
        else:
            img_parser = read_dicom_img_geometry(
                0, image_count, str(image_path)
            )
            volume_shape = (
                int(img_parser.recon_slices),
                int(img_parser.recon_cols),
                int(img_parser.recon_rows),
            )
            logger.info("Loaded geometry from %s: %s", image_path, img_parser)
    else:
        values = {
            "image_shape": image_shape,
            "image_position_first": image_position_first,
            "image_position_last": image_position_last,
            "z_pixel_spacing": z_pixel_spacing,
            "table_height": table_height,
            "reconstruction_target_center": reconstruction_target_center,
            "pixel_spacing": pixel_spacing,
        }
        missing = [name for name, value in values.items() if value is None]
        if missing:
            raise ValueError(
                "Missing no-reference metadata: "
                + ", ".join("--" + name.replace("_", "-") for name in missing)
            )
        img_parser = _manual_image_parser(
            image_shape=image_shape,
            image_position_first=image_position_first,
            image_position_last=image_position_last,
            z_pixel_spacing=z_pixel_spacing,
            table_height=table_height,
            reconstruction_target_center=reconstruction_target_center,
            pixel_spacing=pixel_spacing,
        )
        volume_shape = (
            int(img_parser.recon_slices),
            int(img_parser.recon_rows),
            int(img_parser.recon_cols),
        )

    projection_path = Path(proj_folder)
    projection_count = _resolve_count(str(projection_path))
    if projection_count <= 0:
        raise ValueError(f"No projection DICOM files found in {projection_path}")
    if isinstance(projection_downsample_factor, bool) or not isinstance(projection_downsample_factor, int):
        raise TypeError("projection_downsample_factor must be an integer")
    if projection_downsample_factor <= 0:
        raise ValueError("projection_downsample_factor must be positive")
    sinogram, proj_parser = read_dicom(
        0,
        projection_count,
        str(projection_path),
        projection_downsample_factor=projection_downsample_factor,
        img_parser=img_parser
    )

    # reverse the reconstruction order from head-to-foot to foot-to-head, vice versa
    # If view order is reversed, the sinogram and geometry builder must both see it.
    if reverse_projection_order:
        sinogram = np.ascontiguousarray(sinogram[::-1, :, ::-1])
    else:
        sinogram = np.ascontiguousarray(sinogram[:, :, ::-1])

    geometry = SimpleNamespace(
        **build_geometry_dict(
            proj_parser,
            img_parser,
            if_reverse_projection_order=reverse_projection_order,
            detector_cols_center=detector_cols_center,
        )
    )
    return LoadedReconstructionScan(
        sinogram=sinogram.astype(np.float32, copy=False),
        volume_shape=volume_shape,
        geometry=geometry,
        proj_parser=proj_parser,
        img_parser=img_parser,
        reference_images=reference_images,
    )

def _save_slice_dicom(
    slice_xy: np.ndarray,
    index_1based: int,
    output_folder: str,
    prefix: str,
    window_center: float | None = None,
    window_width: float | None = None,
    save_type: np.dtype | type = np.int16,
):
    try:
        from pydicom.dataset import Dataset, FileDataset
        from pydicom.filewriter import dcmwrite
        from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    except Exception as exc:
        raise ImportError("pydicom is required for DICOM export. Install with: pip install pydicom") from exc

    pixel_data = np.asarray(np.round(slice_xy), dtype=np.dtype(save_type))

    file_meta = Dataset()
    file_meta.MediaStorageSOPClassUID = generate_uid()
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    os.makedirs(output_folder, exist_ok=True)
    out_path = os.path.join(output_folder, f"{prefix}_{index_1based:04d}.dcm")
    ds = FileDataset(out_path, {}, file_meta=file_meta, preamble=b"\0" * 128)

    now = datetime.now()
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.Modality = "CT"
    ds.SeriesDescription = "Katsevich Reconstruction"
    ds.InstanceNumber = int(index_1based)
    ds.ContentDate = now.strftime("%Y%m%d")
    ds.ContentTime = now.strftime("%H%M%S")

    ds.Rows = int(pixel_data.shape[0])
    ds.Columns = int(pixel_data.shape[1])
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.RescaleSlope = 1
    ds.RescaleIntercept = 0
    if window_center is not None:
        ds.WindowCenter = float(window_center)
    if window_width is not None:
        ds.WindowWidth = float(window_width)
    ds.PixelData = pixel_data.tobytes()
    dcmwrite(
        out_path,
        ds,
        enforce_file_format=True,
        little_endian=True,
        implicit_vr=False,
    )

def _save_dicom_volume(
    volume_zyx: np.ndarray,
    output_folder: Path,
    prefix: str = "RF",
    window_center: float = 0.0,
    window_width: float = 1000.0,
    start_index_1based: int = 1,
) -> None:
    output_folder.mkdir(parents=True, exist_ok=True)
    volume = np.asarray(volume_zyx, dtype=np.float32)
    total = int(volume.shape[0])
    for z_idx in range(total):
        _save_slice_dicom(
            slice_xy=volume[z_idx],
            index_1based=int(start_index_1based) + z_idx,
            output_folder=str(output_folder),
            prefix=prefix,
            window_center=window_center,
            window_width=window_width,
        )
        logger.debug("[%d/%d] Saved DICOM slice", z_idx + 1, total)
    logger.info("DICOM files saved to %s", output_folder)
