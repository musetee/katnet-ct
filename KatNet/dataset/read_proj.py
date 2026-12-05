"""
Projection pixels and DICOM-CT-PD projection-header parsing.

The Projection data reading and processing part is adapted from helix2fan:

https://github.com/faebstn96/helix2fan

"""

import os
import logging
import re
import struct

import numpy as np
import pydicom
import tqdm

from KatNet.logging_utils import is_console_logging_enabled


logger = logging.getLogger(__name__)


def _natural_file_name_key(file_name: str):
    """Sort digit groups numerically instead of lexicographically.

    For example, slice names ending in ``.1.dcm``, ``.2.dcm``, and
    ``.10.dcm`` are returned in the order 1, 2, 10.
    """
    return tuple(
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", file_name)
    )


def _naturally_sorted_file_names(folder: str, *, dicom_only: bool) -> list[str]:
    file_names = [
        name
        for name in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, name))
        and (
            not dicom_only
            or name.lower().endswith((".dcm", ".ima"))
        )
    ]
    return sorted(file_names, key=_natural_file_name_key)

def _resolve_count(folder: str) -> int:
    return len([name for name in os.listdir(folder) if name.lower().endswith(".dcm")])

def unpack_tag(data, tag):
    """Return a scalar float from decoded standard or raw private DICOM tags."""
    value = data[tag].value
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if len(raw) != 4:
            raise ValueError(
                f"Tag {tag:#010x} contains {len(raw)} raw bytes; expected one float32"
            )
        return struct.unpack("<f", raw)[0]
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(
                f"Tag {tag:#010x} contains {len(value)} values; expected one scalar"
            )
        value = value[0]
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"Tag {tag:#010x} cannot be converted to float: "
            f"type={type(value).__name__}, value={value!r}"
        ) from exc

def read_proj_slice(folder: str, file_slice: slice) -> np.ndarray:
    """Read a contiguous range of projection DICOMs without tqdm. Returns (N, cols, rows) float32."""
    file_names = _naturally_sorted_file_names(folder, dicom_only=True)
    file_names = file_names[file_slice]
    result = None
    for i, fname in enumerate(file_names):
        ds = pydicom.dcmread(os.path.join(folder, fname))
        arr = np.frombuffer(ds.PixelData, "H").astype(np.float32).reshape([ds.Columns, ds.Rows], order="F")
        arr = arr * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
        if result is None:
            result = np.empty((len(file_names), ds.Columns, ds.Rows), dtype=np.float32)
        result[i] = arr
    return result


def read_projections(folder, indices, calibration=True, *, image_series=False):
    """ Read DICOM-CT-PD projection data following the DICOM-CT-PD User Manual Version 3
    of the TCIA LDCT-and-Projection-data.

    :param folder: full path to projection data folder
    :param indices: slice object that describes the range of helical projections to be loaded
    :param image_series: Honor signed CT image pixels. CT-PD projections use unsigned words.
    :return: An array containing the loaded DICOM projections to access header information, the raw projection data
    """
    datasets = []

    logger.debug("======= Load DICOM Data =======")
    
    # Get the relevant file names.
    file_names = _naturally_sorted_file_names(folder, dicom_only=True)
    
    if len(file_names) == 0:
        # Some exports have no file extension, so read every file in the folder.
        logger.debug("No .dcm/.ima files found in %s; reading all files", folder)
        file_names = _naturally_sorted_file_names(folder, dicom_only=False)
    else:
        # print first 5 file names row by row to check
        logger.debug("Found %d DICOM files in %s", len(file_names), folder)
        logger.debug("First 5 DICOM files:")
        for fname in file_names[:5]:
            logger.debug("%s", fname)
    file_names = file_names[indices]

    raw_projections = None
    logger.info("Loading DICOM data from %s", folder)
    for i, file_name in enumerate(
        tqdm.tqdm(
            file_names,
            "Loading dicom data",
            # disable=not is_console_logging_enabled("DEBUG"),
        )
    ):
        # Read the DICOM projection.
        dataset = pydicom.dcmread(folder + '/' + file_name)

        # Get required information.
        rows = dataset.Rows # 736
        cols = dataset.Columns # 64
        # print(f"Loading projection {i}: file {file_name}, shape cols, rows ({cols}, {rows})")
        # hu_factor = float(dataset[0x70411001].value)  # WaterAttenuationCoefficient, see manual for HU conversion.
        rescale_intercept = dataset.RescaleIntercept
        rescale_slope = dataset.RescaleSlope

        # rescale_intercept = -0.197742
        # rescale_slope = 0.000193112

        if image_series and getattr(dataset, "PixelRepresentation", 0) == 1:
            # pydicom sign-extends BitsStored. KatNet stores each plane as (cols, rows).
            proj_array = dataset.pixel_array.T.astype(np.float32)
        else:
            proj_array = np.frombuffer(dataset.PixelData, 'H').astype(np.float32)
            proj_array = proj_array.reshape([cols, rows], order='F')

        # Rescale array according to the TCIA (LDCT-and-Projection-data) DICOM-CT-PD User Manual Version 3.
        if calibration:
            proj_array *= rescale_slope
            proj_array += rescale_intercept

        # Store results.
        if raw_projections is None:
            # We need to load the first dataset before we know the shape.
            raw_projections = np.empty((len(file_names), cols, rows), dtype='float32')

        raw_projections[i] = proj_array # [:, ::-1] 
        datasets.append(dataset)

    return datasets, raw_projections

class DicomParser:
    Manufacturer: str
    angles: np.ndarray
    dangles: np.ndarray
    dz: np.ndarray
    drho: np.ndarray
    nu: int
    nv: int
    du: float
    dv: float
    dv_rebinned: float
    det_central_element: np.ndarray
    dso: float
    dsd: float
    ddo: float
    pitch: float
    nz_rebinned: int
    rotview: int
    projection_downsample_factor: int
    hu_factor: float
    z_positions: np.ndarray
    FlyingFocalSpotMode: str
    det_central_element_all: np.ndarray
    dso_all: np.ndarray
    dsd_all: np.ndarray
    det_central_ZPosition_all: np.ndarray
    RescaleSlope: float
    RescaleIntercept: float
    pitch_factor_read_from_proj_parser: float

def extract_dicom_datahead_to_proj_parser(data_headers: list[pydicom.dataset.Dataset], verbose: bool = True, img_parser = None) -> DicomParser:
    manufacturer = data_headers[0].Manufacturer if hasattr(data_headers[0], 'Manufacturer') else "Unknown"
    # Read geometry information from the DICOM headers following instructions from the
    # TCIA (LDCT-and-Projection-data) DICOM-CT-PD User Manual Version 3.
    DetectorShape = data_headers[0][0x7029100B].value.decode('utf-8') if 0x7029100B in data_headers[0] else "â€œCYLINDRICALâ€"
    nu = data_headers[0].Rows
    nv = data_headers[0].Columns
    du = unpack_tag(data_headers[0], 0x70291002)  # DetectorElementTransverseSpacing
    dv = unpack_tag(data_headers[0], 0x70291006)  # DetectorElementAxialSpacing
    det_central_element = np.array(struct.unpack('2f', data_headers[0][0x70311033].value))
    try:
        det_central_element_all = np.array([np.array(struct.unpack('2f', d[0x70311033].value)) for d in data_headers])  # Central element of the detector
    except Exception as e:
        logger.warning("Error occurred while unpacking det_central_element_all: %s", e)
        det_central_element_all = np.array([])

    # gantry rotation angle
    rotview = int.from_bytes(data_headers[0][0x70331013].value, byteorder='little')
    try: # try to read the gantry angle from the DICOM headers, if not available, calculate it uniformlly
        angles = np.array([unpack_tag(d, 0x70311001) for d in data_headers])  # DetectorFocalCenterAngularPosition
        angles = np.unwrap(angles)
    except Exception as e: # if not available, calculate it mannually
        logger.warning("Error occurred while unpacking angles: %s", e)
        angle_start = unpack_tag(data_headers[0], 0x70311001)  # DetectorFocalCenterAngularPosition
        angles = np.array([i * 2 * np.pi / rotview for i in range(len(data_headers))]) + angle_start  

    dso = unpack_tag(data_headers[0], 0x70311003)  # DetectorFocalCenterRadialDistance
    dsd = unpack_tag(data_headers[0], 0x70311031)  # ConstantRadialDistance
    ddo = (unpack_tag(data_headers[0], 0x70311031) - unpack_tag(data_headers[0], 0x70311003))
    try:
        dso_all = np.array([unpack_tag(d, 0x70311003) for d in data_headers])  # r_0
        dsd_all = np.array([unpack_tag(d, 0x70311031) for d in data_headers])  # r_const
    except Exception as e:
        logger.warning("Error occurred while unpacking dso_all or dsd_all: %s", e)
        dso_all = np.array([])
        dsd_all = np.array([])

    try: # try to read the detector central Z position from the DICOM headers, if not available, calculate it uniformlly
        z_positions = np.array([unpack_tag(d, 0x70311002) for d in data_headers])  # DetectorFocalCenterAxialPosition
        pitch = ((z_positions[-1] - z_positions[0]) / ((np.max(angles) - np.min(angles)) / (2 * np.pi)))  # Mayo does not include the tag TableFeedPerRotation
    except Exception as e: # if not available, calculate it mannually
        logger.warning("Error occurred while unpacking z_positions: %s", e)
        table_feed_per_rotation = img_parser.table_feed_per_rotation if img_parser is not None else 0.0  # TableFeedPerRotation
        z_positions_first_20 = np.array([unpack_tag(d, 0x70311002) for d in data_headers[:20]])  # DetectorFocalCenterAxialPosition
        pitch_positive = z_positions_first_20[-1] > z_positions_first_20[0]  # determine basedon z increases or decreases by z_positions_first_20
        pitch = table_feed_per_rotation if pitch_positive else - table_feed_per_rotation
        z_start = unpack_tag(data_headers[0], 0x70311002)  # DetectorFocalCenterAxialPosition
        z_positions = np.array([i * pitch/len(data_headers) for i in range(len(data_headers))]) + z_start

    # calculate the spiral pitch factor, which is the ratio of the table feed per rotation to the detector axial coverage.
    calcualte_spiral_pitch_factor = abs(pitch / (nv * dv))
    calculate_spiral_pitch_factor_calibrated = calcualte_spiral_pitch_factor * dsd/dso
    pitch_factor_read_from_proj_parser = unpack_tag(data_headers[0], 0x00189311) if 0x00189311 in data_headers[0] else None

    FlyingFocalSpotMode = data_headers[0][0x7033100E].value.decode('utf-8')  
    try:
        dangles = np.array([unpack_tag(d, 0x7033100B) for d in data_headers])  # SourceAngularPositionShift, Flying focal spot dphi
        dz = np.array([unpack_tag(d, 0x7033100C) for d in data_headers])  # SourceAxialPositionShift, Flying focal spot dz
        drho = np.array([unpack_tag(d, 0x7033100D) for d in data_headers])  # SourceRadialDistanceShift, Flying focal spot drho
    except Exception as e:
        logger.warning("Error occurred while unpacking dangles, dz, or drho: %s", e)
        dangles = np.zeros(len(data_headers))
        dz = np.zeros(len(data_headers))
        drho = np.zeros(len(data_headers))
    RescaleSlope = data_headers[0].RescaleSlope if hasattr(data_headers[0], 'RescaleSlope') else 0.00019156417041
    RescaleIntercept = data_headers[0].RescaleIntercept if hasattr(data_headers[0], 'RescaleIntercept') else -0.2386586066034
    dv_rebinned = 1  # [mm] Detector pixel v width of rebinned sinogram.
    nz_rebinned = int((z_positions[-1] - z_positions[0]) / dv_rebinned)
    hu_factor = float(data_headers[0][0x70411001].value)  if 0x70411001 in data_headers[0] else 0.0192  # WaterAttenuationCoefficient (see manual for HU conversion)

    # print out the loaded parameters for verification.
    if verbose:
        logger.debug("Projection manufacturer: %s.", manufacturer)

        logger.debug("==== Detector ====")
        logger.debug("Detector shape: %s", DetectorShape)
        logger.debug("Number of detector pixels nu (transverse): %s", nu)
        logger.debug("Number of detector pixels nv (axial): %s", nv)
        logger.debug("Detector pixel spacing du (mm): %s", du)
        logger.debug("Detector pixel spacing dv (mm): %s", dv)
        logger.debug("Central element of the detector (u,v): %s", det_central_element)

        logger.debug("==== Scan Geometry ====")
        logger.debug("Angles (rad): %s", angles)
        logger.debug("Source-object distance dso (mm): %s", dso)
        logger.debug("Source-detector distance dsd (mm): %s", dsd)
        logger.debug("Detector-object distance ddo (mm): %s", ddo)
        logger.debug("Pitch of helical trajectory (mm): %s", pitch)
        logger.debug("Read Pitch Factor: %s", pitch_factor_read_from_proj_parser)
        logger.debug("Calculated Spiral Pitch Factor: %s", calcualte_spiral_pitch_factor)
        logger.debug(
            "Calculated Spiral Pitch Factor (calibrated): %s",
            calculate_spiral_pitch_factor_calibrated,
        )
        logger.debug("Z0 Axial positions of projections (mm): %s", z_positions)
        logger.debug("Number of projections per 2pi rotation: %s", rotview)
        
        logger.debug("==== Flying Focal Spot ====")
        logger.debug("Flying focal spot mode: %s", FlyingFocalSpotMode)
        logger.debug("Flying focal spot correction dphi (rad): %s", dangles)
        logger.debug("Flying focal spot correction dz (mm): %s", dz)
        logger.debug("Flying focal spot correction drho (mm): %s", drho)
        
        logger.debug("==== Rescale Parameters ====")
        logger.debug("Rescale Slope: %s", RescaleSlope)
        logger.debug("Rescale Intercept: %s", RescaleIntercept)

        logger.debug("==== HU Conversion ====")
        logger.debug("HU conversion factor (WaterAttenuationCoefficient): %s", hu_factor)

    DicomParser.Manufacturer = manufacturer 
    DicomParser.angles = angles
    DicomParser.dangles = dangles
    DicomParser.dz = dz
    DicomParser.drho = drho
    DicomParser.nu = nu
    DicomParser.nv = nv
    DicomParser.du = du
    DicomParser.dv = dv
    DicomParser.dv_rebinned = dv_rebinned
    DicomParser.det_central_element = det_central_element
    DicomParser.dso = dso
    DicomParser.dsd = dsd
    DicomParser.ddo = ddo
    DicomParser.pitch = pitch
    DicomParser.nz_rebinned = nz_rebinned
    DicomParser.rotview = rotview
    DicomParser.hu_factor = hu_factor
    DicomParser.z_positions = z_positions
    DicomParser.FlyingFocalSpotMode = FlyingFocalSpotMode
    DicomParser.det_central_element_all = det_central_element_all
    DicomParser.dso_all = dso_all
    DicomParser.dsd_all = dsd_all
    DicomParser.RescaleSlope = RescaleSlope
    DicomParser.RescaleIntercept = RescaleIntercept
    DicomParser.pitch_factor_read_from_proj_parser = pitch_factor_read_from_proj_parser
    return DicomParser

def read_dicom(idx_proj_start, idx_proj_stop, path_dicom, projection_downsample_factor: int = 1, verbose=True, img_parser = None):
    """ Read DICOM-CT-PD projection data and header information following the DICOM-CT-PD User Manual Version 3
    of the TCIA LDCT-and-Projection-data.

    :param parser: parser containing projection information
    :return: the raw projection data, a parser that contains all relevant DICOM header
    parameters for rebinning and reconstruction
    """
    if isinstance(projection_downsample_factor, bool) or not isinstance(projection_downsample_factor, (int, np.integer)):
        raise TypeError("projection_downsample_factor must be an integer")
    projection_downsample_factor = int(projection_downsample_factor)
    if projection_downsample_factor <= 0:
        raise ValueError("projection_downsample_factor must be positive")
    indices = slice(idx_proj_start, idx_proj_stop, projection_downsample_factor)
    data_headers, raw_projections = read_projections(path_dicom, indices)
    if verbose:
        logger.info(
            "Loaded DICOM projection data with shape %s from %s to %s using "
            "downsample factor %s.",
            raw_projections.shape,
            idx_proj_start,
            idx_proj_stop,
            projection_downsample_factor,
        )
    DicomParser = extract_dicom_datahead_to_proj_parser(data_headers, verbose=verbose, img_parser=img_parser)
    original_rotview = int(DicomParser.rotview)
    if original_rotview % projection_downsample_factor != 0:
        raise ValueError(
            f"Projections per turn ({original_rotview}) must be divisible by "
            f"projection_downsample_factor ({projection_downsample_factor})"
        )
    DicomParser.rotview = original_rotview // projection_downsample_factor
    DicomParser.projection_downsample_factor = projection_downsample_factor
    if verbose:
        logger.info(
            "Downsampled projections per turn: %s / %s = %s",
            original_rotview,
            projection_downsample_factor,
            DicomParser.rotview,
        )
    return raw_projections, DicomParser

def read_proj_headers(idx_proj_start, idx_proj_stop, folder: str) -> list[pydicom.dataset.Dataset]:
    """Read all DICOM headers in a folder. Returns a list of pydicom Dataset objects."""
    indices = slice(idx_proj_start, idx_proj_stop)
    file_names = _naturally_sorted_file_names(folder, dicom_only=True)
    file_names = file_names[indices]
    headers = []
    for fname in tqdm.tqdm(
        file_names,
        # disable=not is_console_logging_enabled("DEBUG"),
    ):
        ds = pydicom.dcmread(os.path.join(folder, fname))
        headers.append(ds)
    DicomParser = extract_dicom_datahead_to_proj_parser(headers)
    return DicomParser


__all__ = [
    "DicomParser",
    "extract_dicom_datahead_to_proj_parser",
    "read_dicom",
    "read_proj_headers",
    "read_proj_slice",
    "read_projections",
    "unpack_tag",
]
