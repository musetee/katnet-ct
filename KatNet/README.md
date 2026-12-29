# KatNet package

[Install](#install) · [Layout](#layout) · [Learnable components](#learnable-reconstruction-components) ·
[Python API](#python-api) · [Detector column centre](#learned-detector-column-centre-diffct) ·
[Logging](#logging-and-geometry-diagnostics) · [Command line](#command-line-baselines)

KatNet packages the differentiable Katsevich reconstruction as one engineering
unit:

```text
projection DICOM -> dataset readers -> geometry
                 -> CF1 -> CF3/CF4/CF5/CF6 -> backprojection -> volume
```

## Install

From the repository root:

```bash
pip install -e .
```

This single editable install sets up `KatNet`, the bundled `dicom_ct_pd` reader (including its scanner cards and calibration CSVs), and the legacy `katnet_diffct` deprecation shim.

## Layout

- `core/`: 6 pure analytical Katsevich kernel modules (`plan`, `filtering`,
  `rebinning`, `pi_line`, `backprojection`, `windows`).
- `trajectory.py`: per-view cone-beam trajectory and detector-surface helpers
  (`helical_trajectory`, `cylindrical_surface`, `flat_surface`,
  `extract_helix_geometry`, `clinical_ffs_offsets`, `HelixGeometry`).
- `functional.py`: free-function `katsevich()` analytical cone-beam
  reconstruction over per-view trajectories.
- `model.py`: `torch.nn.Module` composition of the complete reconstruction.
- `katnet_main.py`: functional `katsevich_reconstruct_pipeline` API.
- `layers/`: CF filtering, frequency windows, weighting maps, and backprojection.
- `dataset/`: projection reading, image-header reading, geometry, and Mayo data.
- `dataset/scanner_cards/`: scanner/data-specific geometry conventions behind
  the unchanged `build_geometry_dict` API; see its [README](dataset/scanner_cards/README.md).
- `io.py`: shared scan loading, calibration, TIFF, and DICOM output.
- `baseline/`: Katsevich, helical FDK, Rebin+FBP, WFBP, FS-Hybrid, SIRT, CGLS,
  and PWLS-Huber ([iterative projectors](../docs/reconstruction.md#iterative-reconstruction) via diffct or CTorch), centre
  calibration, and batch tools.
- `calibration/`: detector column-centre estimation from the projections and
  optional two-ROI HU calibration.
- `correction/`: two-pass bone beam-hardening correction.
- `train/`: mature CF4-window training/inference, optional learnable CF1,
  training losses, scheduling, plotting, and resource-report helpers.

## Learnable reconstruction components

Run from the repository root:

```powershell
python -m KatNet.train.train --config configs/cfg_train_infer/01_train_liver.yaml
python -m KatNet.train.train --config configs/cfg_train_infer/02_infer_liver.yaml
```

Both commands use the same entry point; the inference configuration sets
`training.evaluate_only: true`. These two files are the configurations of the
patient study in the paper. See [train/README.md](train/README.md) for the
module layout.

Training-analysis plots are also available as
`KatNet.train.plot_learned_components`,
`KatNet.train.plot_training_loss_trends`, and `KatNet.train.plot_window`.

## Python API

```python
from KatNet import KatNet

model = KatNet(
    filter_name="none",
    cf5_col_chunk=128,
    backproject_lambda_chunk_size=4,
).cuda()

reconstruction = model(
    sinogram,
    geometry,
    device="cuda",
    z_chunk_size=4,
    cf_batch_size=256,
    stream_filtering=True,
)
```

`KatNet` accepts a `learnable_hilbert_window` module in its constructor, so it
can be placed directly inside a larger trainable network. With no learnable
window, it is the standard unlearned Katsevich reconstruction. Pass
`accelerated=True` (default `False`) to `KatNet`,
`katsevich_reconstruct_pipeline`, or `katsevich` to enable opt-in exact
active-slice skipping, transverse geometry hoisting, and the high-precision
PI-line angular step; see
[opt-in accelerated analytical reconstruction](../docs/reconstruction.md#opt-in-accelerated-analytical-reconstruction).

The functional API creates standard layers automatically when they are not
supplied:

```python
from KatNet import katsevich_reconstruct_pipeline

reconstruction = katsevich_reconstruct_pipeline(
    sinogram,
    geometry,
    device="cuda",
)
```

### Trajectory-based functional API

For cone-beam geometries given as per-view `(src_pos, det_center, det_u_vec, det_v_vec)` frames and a detector-surface callback (`cylindrical_surface` or `flat_surface`):

```python
import numpy as np
import torch
from KatNet import (
    katsevich,
    helical_trajectory,
    cylindrical_surface,
    flat_surface,
)

angles = np.linspace(0.0, 4.0 * np.pi, 1152, endpoint=False)
pitch = 64.0  # mm table feed per turn
traj = helical_trajectory(
    angles,
    pitch * angles / (2.0 * np.pi),
    sod=570.0,
    sdd=1040.0,
)
surface = cylindrical_surface(1040.0)  # or flat_surface() for a flat panel

sino = torch.zeros(1152, 736, 64, device="cuda")
volume = katsevich(
    sino,
    traj,
    (64, 256, 256),
    detector_spacing=(1.0, 1.0),
    voxel_spacing=0.5,
    detector_surface=surface,
    pitch=pitch,
    window="shepp-logan",
)
```

The trajectory and detector-surface API (`KatNet.katsevich`, `KatNet.trajectory`) is an independent Katsevich implementation that follows `diffct` v2 conventions for duck-typed interoperability rather than being derived from `diffct` (`diffct` is not required as a dependency for analytical Katsevich reconstruction). Legacy `import katnet_diffct` re-exports to `KatNet` and emits a `DeprecationWarning`.

## Learned detector column centre (diffct)

The scanner cards place the central detector column at the DICOM
`DetectorCentralElement` plus a fixed per-scanner offset. A wrong column
centre blurs edges and adds streaks. `KatNet.calibration` estimates the centre
of each scan from its own projections, with no reference images. It uses
[diffct](https://github.com/sypsyp97/diffct) (`pip install "diffct>=2.4.2"`)
as a differentiable cone-beam projector of the measured helical trajectory,
including the flying focal spot, with a cylindrical detector.

The estimate minimizes the data misfit of a least-squares reconstruction of a
thin slab, `f(c) = min_x 0.5 ||A(c) x - b||^2`. Each round runs warm-started
CGLS at the current centre `c`, differentiates the misfit with respect to `c`
by autograd, and takes a secant step. The result uses KatNet's convention for
`geometry.detector_cols_center`:

```python
from KatNet.calibration import learn_detector_cols_center
from KatNet.io import load_reconstruction_scan

loaded = load_reconstruction_scan(proj_folder, img_folder=img_folder)
center = learn_detector_cols_center(loaded).detector_cols_center
loaded = load_reconstruction_scan(proj_folder, img_folder=img_folder, detector_cols_center=center)
```

`recon_kat --detector-cols-center` accepts the value. To learn the centre and
compare Katsevich reconstructions with the scanner card centre and the learned
centre against the vendor images on one GPU:

```powershell
python -m KatNet.baseline.calibrate_center `
  --proj-folder path/to/projection_dicoms `
  --img-folder path/to/image_dicoms `
  --output-dir outputs/center
```

`--center-offsets` scores the scanner card centre plus the given offsets
instead. Geometry calibration is described further in
[`docs/scanner_cards_and_calibration.md`](../docs/scanner_cards_and_calibration.md#geometry-calibration).

## Logging and geometry diagnostics

KatNet uses the standard Python logging system throughout. Reconstruction
commands show concise progress at `INFO` and write a detailed `katnet.log` to
the command's `output_dir` by default. The file defaults to `DEBUG`, so it also
contains the projection headers, image-volume metadata, reconstruction
geometry, array summaries, and lower-level reconstruction diagnostics that are
hidden from the normal console output.

All reconstruction commands support the same controls:

```powershell
# Normal progress on screen; keep full geometry diagnostics in the default file
python -m KatNet.baseline.recon_batch --config reconstruction.yaml --log-level INFO

# Only warnings/errors on screen, but retain full DEBUG diagnostics in a file
python -m KatNet.baseline.recon_batch --config reconstruction.yaml `
  --log-level WARNING --log-file outputs/run_01/katnet.log

# Disable file output, or reduce file detail independently
python -m KatNet.baseline.recon_kat ... --no-log-file --log-level ERROR
python -m KatNet.baseline.recon_kat ... --file-log-level INFO
```

Python applications can configure the package without changing root or
third-party loggers:

```python
from KatNet import configure_logging

configure_logging(
    console_level="WARNING",
    log_file="outputs/run_01/katnet.log",
    file_level="DEBUG",
)
```

## Command-line baselines

```powershell
python -m KatNet.baseline.recon_kat --help
python -m KatNet.baseline.recon_batch --config path/to/reconstruction.yaml
python -m KatNet.baseline.recon_fdk --help
python -m KatNet.baseline.recon_rebin_fanbeam_curved --help
python -m KatNet.baseline.recon_sirt --help
python -m KatNet.baseline.recon_cgls --help
python -m KatNet.baseline.calibrate_center --help
```

[SIRT, CGLS and PWLS-Huber](../docs/reconstruction.md#iterative-reconstruction) accept
`--backend diffct` (default) or `--backend ctorch`. The latter requires a
[separate CTorch installation](../docs/reconstruction.md#optional-ctorch-projector).
In Python, pass `projector="ctorch"` to `build_projector`, `run_sirt` or
`reconstruct_pwls_huber_diffct`. The `backend` keyword of `build_projector`
selects a diffct kernel only.

The CTorch adapter converts column angles to arc lengths in mm and maps
table motion and focal shifts separately. A radial focal shift changes the
modelled curvature slightly. The adapter rejects an estimated displacement
above 0.02 column pitches at the detector edge.

The SIRT command is a standalone iterative validation path; it is not part of
`recon_batch`. It reuses KatNet's scanner and reconstruction geometry and runs
diffct's SIRT with the cylindrical detector of the scan:

```powershell
python -m KatNet.baseline.recon_sirt `
  --proj-folder path/to/projection_dicoms `
  --img-folder path/to/image_dicoms `
  --output-dir outputs/sirt `
  --iterations 50
```

By default this writes a float32 volume to `outputs/sirt/reconstruction.tiff`.
Add `--save-dicom` to write DICOM slices under the configured output subfolder
instead. diffct's native kernels use cubic voxels, so the reconstruction uses
the in-plane pixel spacing along z as well and is linearly resampled to the
requested slices. diffct splits the work into GPU-sized blocks itself, so the
full volume is reconstructed in one pass.

While SIRT is running, `nvidia-smi` samples device-wide memory and utilization
to `outputs/sirt/gpu_memory.csv`. The default interval is one second; change
it with `--gpu-memory-sample-interval-seconds` or disable it with
`--no-gpu-memory-monitor`. Device-wide measurements include memory used by
other processes on the selected GPU.

Use `--projection-downsample-factor N` for a faster initial experiment.

`recon_batch` keeps final reconstructions separate from reports. For a case with
`dicom_subfolder: patient_01/ld` and
`report_subfolder: patient_01/ld_report`, its output layout is:

```text
output_dir/
  kat/
    patient_01/ld/
      reconstruction.tiff (or the DICOM slices directly)
    patient_01/ld_report/
      katsevich_timing.log
      gpu_memory.log
  fdk/
    patient_01/ld/
      reconstruction.tiff (or the DICOM slices directly)
    patient_01/ld_report/
      fdk_timing.log
      gpu_memory.log
  rebin/
    patient_01/ld/
      reconstruction.tiff (or the DICOM slices directly)
    patient_01/ld_report/
      rebin_curved_fanbeam_timing.log
      gpu_memory.log
```

If `report_subfolder` is omitted, it defaults to a sibling named from the
reconstruction folder, such as `patient_01/ld_report`.
