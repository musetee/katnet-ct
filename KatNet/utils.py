import os
import csv
import logging
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Mapping, Tuple
import torch.nn.functional as F

import numpy as np
import torch

from typing import Dict, Optional, Tuple
import pdb


logger = logging.getLogger(__name__)


def configure_training_file_logging(output_dir: str | Path) -> Path:
    """Write all root-logger messages to output_dir/training.log."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "training.log"
    resolved = log_path.resolve()
    root_logger = logging.getLogger()
    if root_logger.level > logging.INFO:
        root_logger.setLevel(logging.INFO)
    if not any(
        isinstance(handler, logging.FileHandler)
        and Path(handler.baseFilename).resolve() == resolved
        for handler in root_logger.handlers
    ):
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
        )
        root_logger.addHandler(handler)
    return log_path

def save_to_tiff_stack(array, file):
    '''

    :param array: Array to save
    :param file: Path object to save to
    '''
    if not file.parent.is_dir():
        file.parent.mkdir(parents=True, exist_ok=True)
    if not (file.name.endswith('.tif') or file.name.endswith('.tiff')):
        raise FileNotFoundError('File has to be tif.')
    else:
        from skimage.io import imsave
        imsave(file, array, plugin='tifffile', check_contrast=False)

def save_dicom_projs(
    projs: np.ndarray,
    output_folder: str | Path,
    prefix: str = "proj",
    *,
    input_axis_order: str = "views_rows_cols",
    rescale_slope: float = 1.0e-4,
    rescale_intercept: float = 0.0,
    save_type: np.dtype | type = np.int32,
    series_description: str = "Projection Data",
    start_index_1based: int = 1,
) -> Path:
    """Save non-integer projection data as DICOM files.

    The projection values are stored as integer ``PixelData`` with
    ``RescaleSlope`` and ``RescaleIntercept``.  This is more compatible than
    DICOM Float Pixel Data, while still allowing non-integer values to be
    reconstructed by readers as::

        real_value = stored_value * RescaleSlope + RescaleIntercept

    Parameters
    ----------
    projs:
        Projection array.  Default shape is ``(views, rows, cols)``.
    output_folder:
        Folder where one DICOM file per projection will be written.
    prefix:
        File prefix, for example ``proj`` gives ``proj_0001.dcm``.
    input_axis_order:
        One of ``views_rows_cols``, ``views_cols_rows``, ``rows_cols_views``,
        or ``cols_rows_views``.  Data are saved as ``(views, rows, cols)``.
    rescale_slope:
        Float step represented by one stored integer count.  Smaller values
        preserve more decimals but increase overflow risk.
    rescale_intercept:
        Offset used before integer storage.
    save_type:
        Integer dtype for PixelData, usually ``np.int16`` or ``np.int32``.

    Returns
    -------
    Path
        The output folder path.
    """
    try:
        from pydicom.dataset import Dataset, FileDataset
        from pydicom.filewriter import dcmwrite
        from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    except Exception as exc:
        raise ImportError(
            "pydicom is required for DICOM projection export. Install with: pip install pydicom"
        ) from exc

    if float(rescale_slope) == 0.0:
        raise ValueError("rescale_slope must be non-zero")

    save_dtype = np.dtype(save_type)
    if not np.issubdtype(save_dtype, np.integer):
        raise ValueError("save_type must be an integer dtype for standard DICOM PixelData")

    arr = np.asarray(projs, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"projs must be a 3D array, got shape {arr.shape}")

    if input_axis_order == "views_rows_cols":
        arr_vrc = arr
    elif input_axis_order == "views_cols_rows":
        arr_vrc = np.transpose(arr, (0, 2, 1))
    elif input_axis_order == "rows_cols_views":
        arr_vrc = np.transpose(arr, (2, 0, 1))
    elif input_axis_order == "cols_rows_views":
        arr_vrc = np.transpose(arr, (2, 1, 0))
    else:
        raise ValueError(
            "input_axis_order must be one of: views_rows_cols, views_cols_rows, "
            "rows_cols_views, cols_rows_views"
        )

    out_dir = Path(output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype_info = np.iinfo(save_dtype)
    bits_allocated = int(save_dtype.itemsize * 8)
    pixel_representation = 0 if np.issubdtype(save_dtype, np.unsignedinteger) else 1
    study_uid = generate_uid()
    series_uid = generate_uid()
    now = datetime.now()

    for view_idx in range(arr_vrc.shape[0]):
        stored_float = (arr_vrc[view_idx] - float(rescale_intercept)) / float(rescale_slope)
        stored_float = np.round(stored_float)
        if stored_float.min() < dtype_info.min or stored_float.max() > dtype_info.max:
            logger.warning(
                "Projection %d is clipped to %s range [%d, %d]. "
                "Increase rescale_slope or use a wider save_type.",
                view_idx,
                save_dtype,
                dtype_info.min,
                dtype_info.max,
            )
            stored_float = np.clip(stored_float, dtype_info.min, dtype_info.max)
        pixel_data = np.asarray(stored_float, dtype=save_dtype)

        file_meta = Dataset()
        file_meta.MediaStorageSOPClassUID = generate_uid()
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = generate_uid()

        index_1based = int(start_index_1based) + view_idx
        out_path = out_dir / f"{prefix}_{index_1based:04d}.dcm"
        ds = FileDataset(str(out_path), {}, file_meta=file_meta, preamble=b"\0" * 128)

        ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.Modality = "CT"
        ds.ImageType = ["DERIVED", "SECONDARY", "PROJECTION"]
        ds.SeriesDescription = str(series_description)
        ds.InstanceNumber = index_1based
        ds.ContentDate = now.strftime("%Y%m%d")
        ds.ContentTime = now.strftime("%H%M%S")

        ds.Rows = int(pixel_data.shape[0])
        ds.Columns = int(pixel_data.shape[1])
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = bits_allocated
        ds.BitsStored = bits_allocated
        ds.HighBit = bits_allocated - 1
        ds.PixelRepresentation = pixel_representation
        ds.RescaleSlope = float(rescale_slope)
        ds.RescaleIntercept = float(rescale_intercept)
        ds.PixelData = pixel_data.tobytes()

        dcmwrite(
            str(out_path),
            ds,
            enforce_file_format=True,
            little_endian=True,
            implicit_vr=False,
        )

    logger.info("Saved %d projection DICOM files to %s", arr_vrc.shape[0], out_dir)
    return out_dir


class TrainingStepLogger:
    """Log mean losses and encountered patient IDs over fixed step windows."""

    def __init__(
        self,
        logger: logging.Logger,
        interval: int = 100,
        *,
        total_steps: int | None = None,
    ):
        self.logger = logger
        self.interval = max(1, int(interval))
        self.total_steps = total_steps
        self._window_start = 1
        self._window_count = 0
        self._metric_sums: dict[str, float] = {}
        self._patients: set[str] = set()

    def update(
        self,
        step: int,
        metrics: Mapping[str, float],
        patients: str | Iterable[str] | None = None,
    ) -> None:
        self._window_count += 1
        for name, value in metrics.items():
            self._metric_sums[name] = self._metric_sums.get(name, 0.0) + float(value)
        if isinstance(patients, str):
            self._patients.add(patients)
        elif patients is not None:
            self._patients.update(str(patient) for patient in patients)
        if step % self.interval == 0:
            self.flush(step)

    def flush(self, step: int) -> None:
        if self._window_count == 0:
            return
        metric_text = " ".join(
            f"{name}={total / self._window_count:.6f}"
            for name, total in sorted(self._metric_sums.items())
        )
        patient_text = ",".join(sorted(self._patients)) or "<unknown>"
        total_text = f"/{self.total_steps}" if self.total_steps is not None else ""
        self.logger.info(
            "steps=%d-%d%s patients=%s %s",
            self._window_start,
            step,
            total_text,
            patient_text,
            metric_text,
        )
        self._window_start = step + 1
        self._window_count = 0
        self._metric_sums.clear()
        self._patients.clear()
try:
    import tifffile
except Exception:
    tifffile = None

try:
    import plotly.graph_objects as go
except Exception:
    go = None

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

class EarlyStopping:
    """Track a scalar metric and request stop after patience stale epochs."""

    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best = None
        self.num_bad_epochs = 0

    @property
    def enabled(self) -> bool:
        return self.patience > 0

    def step(self, value: float) -> bool:
        if not self.enabled:
            return False

        value = float(value)
        if self.best is None or value < self.best - self.min_delta:
            self.best = value
            self.num_bad_epochs = 0
            return False

        self.num_bad_epochs += 1
        return self.num_bad_epochs >= self.patience

def append_training_loss_log(
        output_dir: str,
        epoch: int,
        loss: float,
        lr: Optional[float] = None,
        metrics: Optional[Dict[str, float]] = None,
        prefix: str = "train_loss",
        image_ext: str = "png",
) -> Tuple[Path, Path]:
    """Append one epoch to a text loss log and redraw a Plotly loss curve.

    Files written under output_dir:
        {prefix}_log.txt
        {prefix}_curve.{image_ext}

    Plotly static image export requires kaleido. If it is unavailable, an HTML
    curve is written next to the requested image path and training continues.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{prefix}_log.txt"
    curve_path = out_dir / f"{prefix}_curve.{image_ext}"

    row = {
        "epoch": int(epoch),
        "loss": float(loss),
    }
    if lr is not None:
        row["lr"] = float(lr)
    if metrics:
        for key, value in metrics.items():
            if value is not None:
                row[str(key)] = float(value)

    existing_rows = []
    fieldnames = []
    if log_path.exists():
        with log_path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file, delimiter="\t")
            fieldnames = list(reader.fieldnames or [])
            existing_rows = list(reader)

    for key in row.keys():
        if key not in fieldnames:
            fieldnames.append(key)
    if not fieldnames:
        fieldnames = list(row.keys())

    existing_rows = [old for old in existing_rows if str(old.get("epoch", "")) != str(int(epoch))]
    existing_rows.append({key: row.get(key, "") for key in fieldnames})
    existing_rows.sort(key=lambda item: int(float(item.get("epoch", 0) or 0)))
    with log_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(existing_rows)

    _plot_training_loss_curve(log_path=log_path, curve_path=curve_path)
    return log_path, curve_path


def _plot_training_loss_curve(log_path: Path, curve_path: Path) -> None:
    if go is None:
        note_path = curve_path.with_suffix(".plotly_missing.txt")
        with note_path.open("w", encoding="utf-8") as file:
            file.write("Plotly is not installed, so only the text loss log was written.\n")
        return

    with log_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    if not rows:
        return

    epochs = [int(float(row["epoch"])) for row in rows]
    metric_names = [
        key for key in rows[0].keys()
        if key not in {"epoch", "lr"} and any(row.get(key, "") != "" for row in rows)
    ]

    fig = go.Figure()
    for name in metric_names:
        values = []
        x_vals = []
        for epoch, row in zip(epochs, rows):
            value = row.get(name, "")
            if value == "":
                continue
            x_vals.append(epoch)
            values.append(float(value))
        if values:
            fig.add_trace(go.Scatter(x=x_vals, y=values, mode="lines+markers", name=name))

    fig.update_layout(
        title="Training Loss",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        template="plotly_white",
        width=1000,
        height=600,
    )

    try:
        fig.write_image(str(curve_path))
    except Exception as exc:
        html_path = curve_path.with_suffix(".html")
        fig.write_html(str(html_path))
        note_path = curve_path.with_suffix(".image_export_warning.txt")
        with note_path.open("w", encoding="utf-8") as file:
            file.write(
                "Plotly static image export failed. Install kaleido to write PNG/SVG/PDF images.\n"
                f"Interactive HTML curve was written to: {html_path}\n"
                f"Original error: {exc}\n"
            )
def phantom_objects_3d(
        rows=512,
        columns=512,
        slices=512,
        R=None,
        side=None,
        x_0_sphere=None,
        y_0_sphere=None,
        z_0_sphere=None,
        x_0_cubid=None,
        y_0_cubid=None,
        z_0_cubid=None,
        voxel_size: float=0.04,
        objects_list: list=[]
    ):
    """
    Generate the phantom with +X along columns, +Y along slices, +Z along rows.
    """
    R = rows/8 if R is None else R
    side = rows/16 if side is None else side
    x_0_sphere = 0 if x_0_sphere is None else x_0_sphere
    y_0_sphere = 0 if y_0_sphere is None else y_0_sphere
    z_0_sphere = 0 if z_0_sphere is None else z_0_sphere
    x_0_cubid = rows/8 if x_0_cubid is None else x_0_cubid
    y_0_cubid = rows/8 if y_0_cubid is None else y_0_cubid
    z_0_cubid = 0 if z_0_cubid is None else z_0_cubid
    
    def in_sphere(x, y, z, 
                  R,
                  x_0=0.0,
                  y_0=0.0,
                  z_0=0.0,
                  in_value=1.0,
                  out_value=0.0
        ):
        sphere_3d = np.ones(shape=(rows, columns, slices))*out_value
        sphere_3d[((x-x_0)**2) + ((y-y_0)**2) + ((z-z_0)**2) < (R**2)] = in_value
        return sphere_3d
    
    def in_cuboid(x, y, z, side,
                  x_0=0.0,
                  y_0=0.0,
                  z_0=0.0,
                  in_value=1.0,
                  out_value=0.0
        ):
        cuboid_3d = np.ones(shape=(rows, columns, slices))*out_value
        cuboid_3d[
            ( (x-x_0) > (-0.5*side) ) & ( (x-x_0) < (0.5*side) ) &
            ( (y-y_0) > (-0.5*side) ) & ( (y-y_0) < (0.5*side) ) &
            ( (z-z_0) > (-0.5*side) ) & ( (z-z_0) < (0.5*side) )
        ] = in_value

        return cuboid_3d

    x_coords = np.arange(
        (1-columns)*0.5*voxel_size,
        columns    *0.5*voxel_size,
        voxel_size,
    )
    y_coords = np.arange(
        (1-rows)*0.5*voxel_size,
        rows    *0.5*voxel_size,
        voxel_size,
    )
    z_coords = np.arange(
        (1-slices)*0.5*voxel_size,
        slices    *0.5*voxel_size,
        voxel_size,
    )

    x_coords = np.arange(
        (1-columns)*0.5*voxel_size,
        columns    *0.5*voxel_size,
        voxel_size,
    )
    y_coords = np.arange(
        (1-rows)*0.5*voxel_size,
        rows    *0.5*voxel_size,
        voxel_size,
    )
    z_coords = np.arange(
        (1-slices)*0.5*voxel_size,
        slices    *0.5*voxel_size,
        voxel_size,
    )

    Y, X, Z = np.meshgrid(y_coords, x_coords, z_coords, indexing="ij")

    phantom_array = np.zeros( (rows, columns, slices) )
    '''for i, obj in enumerate(objects_list):
        if obj['type'] == 'sphere':
            phantom_array += in_sphere(X, Y, Z, R=rows/8, x_0=0, y_0=0, z_0=0)
        elif obj['type'] == 'cuboid':
            phantom_array += in_cuboid(X, Y, Z, side=rows/16, x_0=rows/8, y_0=rows/8, z_0=0)'''
    
    if 'sphere' in objects_list:
        phantom_array += in_sphere(X, Y, Z, R=R, x_0=x_0_sphere, y_0=y_0_sphere, z_0=z_0_sphere)
    if 'cuboid' in objects_list:
        phantom_array += in_cuboid(X, Y, Z, side=side, x_0=x_0_cubid, y_0=y_0_cubid, z_0=z_0_cubid)
    # convert to the format that imageJ accepts
    phantom_array = np.asarray(phantom_array, dtype=np.float32, order='C')
    return phantom_array

def plot_wk_index_map_curves_plotly(wk_index_map, col_num, row_num, output_path):
    """
    Create an interactive Plotly visualization of wk_index_map curves.
    
    Parameters:
    -----------
    wk_index_map : np.ndarray
        Index map of shape (n_psi, n_cols)
    col_num : int
        Number of detector columns
    row_num : int
        Number of detector rows
    output_folder : str
        Directory to save the HTML file
    """
    n_psi, n_cols = wk_index_map.shape
    
    fig = go.Figure()
    
    # Add each curve as a trace
    for psi_idx in range(n_psi):
        x_coords = list(range(n_cols))
        y_coords = wk_index_map[psi_idx, :].tolist()
        
        fig.add_trace(go.Scatter(
            x=x_coords,
            y=y_coords,
            mode='lines',
            line=dict(width=1),
            opacity=0.6,
            name=f'ψ index {psi_idx}',
            hovertemplate='<b>Column:</b> %{x}<br><b>Row:</b> %{y:.2f}<br><b>ψ index:</b> ' + str(psi_idx) + '<extra></extra>'
        ))
    
    # Update layout
    fig.update_layout(
        title='Katsevich Curve Rebinning Map (Interactive)',
        xaxis_title='Detector Column Index',
        yaxis_title='Detector Row Index (w)',
        xaxis=dict(range=[0, col_num - 1], showgrid=True),
        yaxis=dict(range=[0, row_num - 1], showgrid=True),
        hovermode='closest',
        showlegend=False,  # Hide legend as there are many curves
        width=1200,
        height=800,
        template='plotly_white'
    )
    
    # Save as HTML
    fig.write_html(output_path)
    logger.info("Interactive wk_index_map plot saved to %s", output_path)
    
    # Show in browser
    # fig.show()
    
    return fig


def calibrate_recon_to_hu(
        recon_zyx: np.ndarray,
        mu_water_raw: Optional[float] = None,
        mu_air_raw: Optional[float] = None,
        hu_water: float = 0.0,
        hu_air: float = -1000.0,
        water_percentile: float = 99.5,
        air_percentile: float = 1.0,
        clip_min: float = -1024.0,
        clip_max: float = 3071.0,
) -> Tuple[np.ndarray, dict]:
    """
    Calibrate reconstructed volume to HU by 2-point linear mapping.

    If mu_water_raw / mu_air_raw are not provided, estimate them from percentiles.
    """
    recon = np.asarray(recon_zyx, dtype=np.float32)

    if mu_water_raw is None:
        mu_water_raw = float(np.percentile(recon, water_percentile))
    if mu_air_raw is None:
        mu_air_raw = float(np.percentile(recon, air_percentile))

    denom = (mu_water_raw - mu_air_raw)
    if abs(denom) < 1e-8:
        logger.warning(
            "Invalid calibration points: mu_water_raw (%s) ~= mu_air_raw (%s)",
            mu_water_raw,
            mu_air_raw,
        )
        hu = np.full_like(recon, fill_value=hu_air, dtype=np.float32)
        info = {}
        return hu, info
    
    hu = hu_air + (recon - mu_air_raw) * (hu_water - hu_air) / denom
    hu = np.clip(hu, clip_min, clip_max).astype(np.float32)

    info = {
        "mu_water_raw": float(mu_water_raw),
        "mu_air_raw": float(mu_air_raw),
        "hu_water": float(hu_water),
        "hu_air": float(hu_air),
        "water_percentile": float(water_percentile),
        "air_percentile": float(air_percentile),
    }
    return hu, info


def _match_volume_shape(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    ref_shape = tuple(reference.shape)
    if tuple(moving.shape) == ref_shape:
        return moving

    for axes in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        moved = np.transpose(moving, axes)
        if tuple(moved.shape) == ref_shape:
            return moved

    raise ValueError(f"Cannot match moving shape {moving.shape} to reference shape {ref_shape}")

def plot2d(slice):
    if plt is None:
        raise ImportError("matplotlib is required for plot2d.")
    plt.imshow(slice, cmap='gray')
    plt.show()

def evaluate_recon_with_phantom(
        recon_zyx: np.ndarray,
        reference_zyx: np.ndarray,
        output_txt: Optional[str] = None,
        eps: float = 1e-8,
) -> dict:
    """
    Evaluate reconstruction against a reference / ground-truth volume.
    """
    recon = np.asarray(recon_zyx, dtype=np.float32)
    reference = _match_volume_shape(recon, np.asarray(reference_zyx, dtype=np.float32))

    recon_flat = recon.reshape(-1)
    reference_flat = reference.reshape(-1)
    diff = recon_flat - reference_flat
   
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    
    reference_min = float(np.min(reference_flat))
    reference_max = float(np.max(reference_flat))
    dr = max(reference_max - reference_min, eps)
    psnr = float(20.0 * np.log10(dr / max(rmse, eps)))

    nrmse = float(rmse / dr)

    # calculate psnr_recon
    recon_min = float(np.min(recon_flat))
    recon_max = float(np.max(recon_flat))
    dr_recon = max(recon_max - recon_min, eps)
    psnr_recon = float(20.0 * np.log10(dr_recon / max(rmse, eps)))

    try:
        from skimage.metrics import structural_similarity as ssim
        ssim_vals = []
        for z_idx in range(recon.shape[0]):
            recon_slice = np.clip(recon[z_idx], -1000, 1000)
            reference_slice = np.clip(reference[z_idx], -1000, 1000)
            ssim_vals.append(
                float(ssim(recon_slice, reference_slice, data_range=2000))
                )
        mean_ssim = float(np.mean(ssim_vals)) if ssim_vals else float("nan")
    except Exception:
        mean_ssim = float("nan")

    recon_centered = recon_flat - np.mean(recon_flat)
    reference_centered = reference_flat - np.mean(reference_flat)
    corr_num = float(np.sum(recon_centered * reference_centered))
    corr_den = float(np.sqrt(np.sum(recon_centered ** 2) * np.sum(reference_centered ** 2)) + eps)
    corr = float(corr_num / corr_den)

    x_mean = float(np.mean(recon_flat))
    y_mean = float(np.mean(reference_flat))
    cov_xy = float(np.mean((recon_flat - x_mean) * (reference_flat - y_mean)))
    var_x = float(np.mean((recon_flat - x_mean) ** 2)) + eps
    fit_a = cov_xy / var_x
    fit_b = y_mean - fit_a * x_mean
    recon_fit = fit_a * recon_flat + fit_b
    fit_rmse = float(np.sqrt(np.mean((recon_fit - reference_flat) ** 2)))

    metrics = {
        "shape_recon": tuple(recon.shape),
        "shape_reference": tuple(reference.shape),
        "reference_min": reference_min,
        "reference_max": reference_max,
        "recon_min": recon_min,
        "recon_max": recon_max,
        "mae": mae,
        "rmse": rmse,
        "nrmse": nrmse,
        "psnr": psnr,
        "psnr_recon": psnr_recon,
        "mean_ssim": mean_ssim,
        "ssim_vals": ssim_vals,
        "corr": corr,
        "fit_scale_a": float(fit_a),
        "fit_bias_b": float(fit_b),
        "fit_rmse": fit_rmse,
    }

    if output_txt is not None:
        os.makedirs(os.path.dirname(output_txt), exist_ok=True)
        with open(output_txt, "w", encoding="utf-8") as file:
            for key, value in metrics.items():
                file.write(f"{key}: {value}\n")

    return metrics

def load_curve_sinogram(sinogram_path: str) -> np.ndarray:
    if tifffile is None:
        raise ImportError("tifffile is required to load curve sinograms.")
    sinogram = tifffile.imread(sinogram_path)
    return sinogram.transpose(0, 2, 1)

def plot_save_2_imgs(img1, img2, title1="Image 1", title2="Image 2", save_path=None):
    if plt is None:
        raise ImportError("matplotlib is required for plot_save_2_imgs.")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img1, cmap='gray')
    axes[0].set_title(title1)
    axes[0].axis('off')
    
    axes[1].imshow(img2, cmap='gray')
    axes[1].set_title(title2)
    axes[1].axis('off')

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path)
        logger.info("Saved visualization to: %s", save_path)
    plt.close()

@dataclass
class ScanGeometry:
    sod: float
    sdd: float
    detector_cols: int
    detector_rows: int
    detector_psize_u: float
    detector_psize_w: float
    cunter_clockwise_factor: int = 1


@dataclass
class VolumeBounds:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float


def build_fanbeam_rays(
    angles: torch.Tensor,
    z_pos: torch.Tensor,
    geometry: ScanGeometry,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    u_coords = (torch.arange(geometry.detector_cols, device=device, dtype=torch.float32)
                - geometry.detector_cols / 2.0 + 0.5) * geometry.detector_psize_u
    src_x = geometry.sod * torch.cos(angles)
    src_y = geometry.sod * torch.sin(angles)
    det_center_x = -(geometry.sdd - geometry.sod) * torch.cos(angles)
    det_center_y = -(geometry.sdd - geometry.sod) * torch.sin(angles)
    src = torch.stack([src_x, src_y, z_pos], dim=-1)
    det_center = torch.stack([det_center_x, det_center_y, z_pos], dim=-1)
    u_axis = torch.stack([-torch.sin(angles), torch.cos(angles), torch.zeros_like(angles)], dim=-1)

    det_pos = det_center.unsqueeze(1) + u_axis.unsqueeze(1) * u_coords.view(1, -1, 1)
    origins = src.unsqueeze(1).expand_as(det_pos)
    directions = F.normalize(det_pos - origins, dim=-1)
    return origins.reshape(-1, 3), directions.reshape(-1, 3)


def build_helical_rays(
    angles: torch.Tensor, 
    z_pos: torch.Tensor, 
    u_idx: torch.Tensor=None, 
    v_idx: torch.Tensor=None, 
    geometry: ScanGeometry=None,
    device: torch.device=None,
    debug: bool=False
) -> Tuple[torch.Tensor, torch.Tensor]:
    '''
    Docstring for build_helical_rays

    the input u_idx and v_idx are uncorrelated, they individually build the needed (u,v) points
    '''
    if u_idx is None:
        u_idx = torch.arange(geometry.detector_cols, device=device)
    if v_idx is None:
        v_idx = torch.arange(geometry.detector_rows, device=device)
    u_coords = (u_idx.to(torch.float32) - geometry.detector_cols / 2.0 + 0.5) * geometry.detector_psize_u # shape (nu,)
    v_coords = (v_idx.to(torch.float32) - geometry.detector_rows / 2.0 + 0.5) * geometry.detector_psize_w

    src_x = geometry.sod * torch.cos(angles) # rotate source position  
    src_y = geometry.sod * torch.sin(angles)
    det_center_x = -(geometry.sdd - geometry.sod) * torch.cos(angles)
    det_center_y = -(geometry.sdd - geometry.sod) * torch.sin(angles)

    src = torch.stack([src_x, src_y, z_pos], dim=-1)
    det_center = torch.stack([det_center_x, det_center_y, z_pos], dim=-1) # shape: (angles.shape[0], 3)

    e_u = torch.stack([-torch.sin(angles), torch.cos(angles), torch.zeros_like(angles)], dim=-1) # shape: (angles.shape[0], 3)
    e_v = torch.tensor([0.0, 0.0, 1.0], device=device).view(1, 3).expand_as(e_u) # shape: (angles.shape[0], 3)
    e_w = torch.stack([torch.cos(angles), torch.sin(angles), torch.zeros_like(angles)], dim=-1) # shape: (angles.shape[0], 3)
    det_pos = (
        det_center.unsqueeze(1).unsqueeze(1)
        + e_u.unsqueeze(1).unsqueeze(1) * u_coords.view(1, -1, 1, 1)
        + e_v * v_coords.view(1, 1, -1, 1)) # shape: (angles.shape[0], nu, nv, 3) after broadcasting
    origins = src.unsqueeze(1).unsqueeze(1).expand_as(det_pos) # shape: (angles.shape[0], nu, nv, 3)
    directions = F.normalize(det_pos - origins, dim=-1) # shape: (angles.shape[0], nu, nv, 3)
    # reshape to (num_rays, 3)
    return origins.reshape(-1, 3), directions.reshape(-1, 3), e_u, e_v, e_w
