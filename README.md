<h1 align="center">KatNet</h1>

<p align="center">
  <b>Differentiable Katsevich reconstruction for real helical CT projection data</b>
</p>

<p align="center">
  <a href="https://katnet.musetee.org"><img src="https://img.shields.io/badge/Live%20Demo-katnet.musetee.org-0ea5e9?style=flat-square" alt="Live demo"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2563eb?style=flat-square" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776ab?style=flat-square" alt="Python 3.11 | 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.5%20%7C%202.7-ee4c2c?style=flat-square" alt="PyTorch 2.5 | 2.7">
  <img src="https://img.shields.io/badge/Paper-Submitted%20to%20PMB-64748b?style=flat-square" alt="Paper: submitted to Physics in Medicine &amp; Biology">
  <a href="https://doi.org/10.5281/zenodo.25642919"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25642919-1d4ed8?style=flat-square" alt="DOI: 10.5281/zenodo.25642919"></a>
</p>

<p align="center">
  <a href="#interactive-demos"><b>Demos</b></a> ·
  <a href="#pipeline"><b>Pipeline</b></a> ·
  <a href="#reconstruction-gallery"><b>Gallery</b></a> ·
  <a href="#reconstruction-methods"><b>Methods</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#python-api"><b>Python API</b></a> ·
  <a href="#repository-map"><b>Repository map</b></a> ·
  <a href="#citation"><b>Citation</b></a>
</p>

KatNet is a PyTorch framework that connects measured helical CT projections, scanner geometry, and the vendor image grid inside a single differentiable pipeline. Every analytical stage of the exact Katsevich algorithm (`CF1`–`CF6` and chunked PI-line backprojection) is implemented as a PyTorch module, allowing physical parameters inside the reconstruction—such as a 32-knot Hilbert apodization window—to be optimized directly against reference images with zero neural network layers.

<p align="center">
  <a href="https://katnet.musetee.org/3d">
    <img src="docs/assets/katnet_3d_cinema.gif" alt="KatNet reconstruction of a public clinical helical CT scan, shown as a 3D volume with a synchronized axial slice" width="96%"/>
  </a>
  <br>
  <sub>
    Interactive 3D volume of a public clinical helical CT scan with a synchronized axial slice.
    <a href="https://katnet.musetee.org/3d"><b>3D CT Equalizer</b></a> · <a href="https://katnet.musetee.org/geometry"><b>Helical Geometry Playground</b></a> · <a href="https://katnet.musetee.org/phantom"><b>Gaussian phantom</b></a>
  </sub>
</p>

---

## Highlights

- **One pipeline from projections to vendor grids.** Reads measured `DICOM-CT-PD` helical projections and reconstructs directly onto the clinical vendor image grid for voxel-by-voxel comparison.
- **Analytical physics stays analytical.** View differentiation (`CF1`), cosine weighting (`CF2`), κ-line rebinning (`CF3`), Hilbert filtering (`CF4`), backward interpolation (`CF5`), detector weighting (`CF6`), and PI-line backprojection remain exact PyTorch operators with full autograd support.
- **32 learnable knots, zero neural layers.** A lightweight frequency-domain apodization window in `CF4` (32 knots in the paper) learns vendor-matched sharpness and noise suppression end-to-end, then freezes for deterministic inference.
- **Analytical and iterative baselines on identical geometry.** Exact Katsevich, Helical FDK, single-slice Rebin+FBP, helical WFBP and its frequency-split hybrid with Katsevich, plus iterative SIRT, multi-GPU CGLS and PWLS-Huber via [diffct](https://github.com/sypsyp97/diffct), and a two-pass bone beam-hardening correction, all share the same scanner cards, detector-center calibration, and output grid.
- **Scanner cards, geometry calibration & flying focal spot.** Scanner-specific conventions live in small replaceable profiles—cards for public Mayo Clinic GE and Siemens data are built in, and custom cards plug in cleanly. The five geometry offsets of a card are fitted once against vendor images (`KatNet.baseline.calibrate_geometry`). For the Siemens z flying focal spot, Katsevich reconstructs the two focal-spot helices separately (`--ffs two-helix`), and SIRT, CGLS, and PWLS-Huber move each view's source to its focal position.

---

## Pipeline

<p align="center">
  <img src="docs/assets/katnet_pipeline.png" alt="KatNet differentiable Katsevich reconstruction pipeline, learned 32-knot Hilbert window, hold-out liver cohort MAE, and clinical liver ROI comparison" width="100%">
</p>

During training, an image-domain loss against clinical vendor reference images backpropagates through the exact analytical backprojector (`BP`), `CF6`, and `CF5` to update only the 32 frequency knots in `CF4` (`W_φ(ω)`). All other stages keep their exact analytical form and can be run standalone without any learned window.

---

## Reconstruction gallery

All examples below are reconstructed from real, publicly available helical clinical CT projections in the Mayo Clinic *Low Dose CT Image and Projection Data* collection ([LDCT-and-Projection-data](https://doi.org/10.7937/9NPB-2637), TCIA).

### 1. Classical analytical methods vs. 32-knot KatNet (Liver CT)

Axial liver slice comparing classical analytical baselines (**Katsevich**, **Helical FDK**, **Rebin+FBP**) against **KatNet** (learned 32-knot Hilbert window) on the exact same clinical vendor grid, with zoomed liver lesion ROI and signed error maps (`±200 HU`):

<p align="center">
  <img src="docs/assets/gallery_analytical_liver.png" alt="Comparison of Vendor reference, Katsevich, Helical FDK, Rebin+FBP, and KatNet on public Mayo Clinic helical liver CT" width="100%">
</p>

**Hold-out test set summary** (10 clinical liver CT patients, LDCT2020, evaluated voxel-by-voxel against vendor DICOMs):

| Method | Category | MAE (HU) ↓ | PSNR (dB) ↑ | SSIM ↑ |
| :--- | :--- | :---: | :---: | :---: |
| Rebin+FBP | Classical analytical | 48.26 ± 8.52 | 32.92 ± 1.24 | 0.8236 ± 0.0491 |
| Helical FDK | Classical analytical | 40.69 ± 7.37 | 33.77 ± 1.12 | 0.8961 ± 0.0249 |
| Katsevich (No Window) | Exact analytical | 40.98 ± 6.66 | 33.55 ± 1.10 | 0.8662 ± 0.0301 |
| Katsevich (Blackman) | Handcrafted window | 27.06 ± 4.09 | 35.53 ± 0.91 | 0.9393 ± 0.0132 |
| Katsevich (Nuttall) | Handcrafted window | 26.75 ± 4.00 | 35.32 ± 0.89 | 0.9417 ± 0.0119 |
| **KatNet (32-Knot Learned)** | **Differentiable analytical** | **25.85 ± 4.04** | **35.72 ± 0.92** | **0.9435 ± 0.0123** |

<details>
<summary><b>View Hilbert apodization window ablation (No Window · Nuttall · Blackman · Learned 32-Knot)</b></summary>
<br>
<p align="center">
  <img src="docs/assets/gallery_window_ablation.png" alt="Ablation of Hilbert apodization windows: No Window, Nuttall, Blackman, and Learned 32-Knot Window" width="100%">
</p>
</details>

### 2. Analytical vs. iterative reconstruction on the shared geometry (Chest CT)

Using the identical scanner card and `512 × 512 × 314` clinical output grid on public Mayo Clinic chest case `C001` (GE Discovery CT750 HD), KatNet pairs exact single-pass **Katsevich** reconstruction with GPU iterative **SIRT** and **CGLS** powered by [diffct](https://github.com/sypsyp97/diffct):

<p align="center">
  <img src="docs/assets/gallery_iterative_chest.png" alt="Shared-geometry comparison of Vendor reference, Katsevich, diffct SIRT (100 iterations), and diffct CGLS (30 iterations) on Mayo Clinic Chest CT C001" width="100%">
</p>

<sub>
  Note: SIRT (100 iterations, non-negative) and CGLS (30 iterations) shown above are unregularized single-GPU baselines on the clinical image grid without truncation padding—illustrating alignment on the exact same scanner-card geometry rather than a tuned regularized MBIR upper bound.
</sub>

### 3. Multi-vendor iterative CGLS semi-convergence (GE & Siemens `z-FFS`)

With a padded solver grid covering the full helix and cone (`KatNet.baseline.recon_cgls`), multi-GPU `diffct` CGLS handles both **GE Discovery CT750 HD** (`C001`) and **Siemens Definition Flash with z-flying focal spot** (`C002`). Early iterates (`20`–`50`) match clinical smoothness closely, while unregularized convergence (`480`–`1400` iterations) sharpens anatomy while amplifying projection noise (classic semi-convergence):

<p align="center">
  <img src="docs/assets/gallery_cgls_multivendor.png" alt="Multi-vendor diffct CGLS iterations on GE Discovery CT750 HD (C001) and Siemens Definition Flash with z-FFS (C002)" width="100%">
</p>

---

## Reconstruction methods

All nine methods share the same `DICOM-CT-PD` reader, scanner cards, detector-center calibration, and HU-calibrated output grid:

| Method | Family | Autograd | Key characteristic | Entry point |
| :--- | :--- | :---: | :--- | :--- |
| **KatNet (32-Knot)** | Differentiable analytical | Yes | End-to-end learned frequency window in `CF4`, frozen at inference | `python -m KatNet.train.train` |
| **Katsevich** | Exact analytical | Yes | Exact PI-line helical reconstruction (`CF1`–`CF6` + BP), optional windows | `python -m KatNet.baseline.recon_kat` |
| **Helical FDK** | Classical analytical | — | Approximate weighted helical Feldkamp–Davis–Kress baseline | `python -m KatNet.baseline.recon_fdk` |
| **Rebin+FBP** | Classical analytical | — | Single-slice helical-to-fan rebinning with curved-detector FBP | `python -m KatNet.baseline.recon_rebin_fanbeam_curved` |
| **Helical WFBP** | Classical analytical | — | Stierstorfer (2004) weighted FBP: wedge parallel rebinning, all redundant half-turns averaged with the `Q` weight | `python -m KatNet.baseline.recon_wfbp` |
| **FS-Hybrid** | Analytical fusion | — | Shechter (2004) frequency split: low frequencies from Katsevich, high frequencies from WFBP | `python -m KatNet.baseline.fs_hybrid` |
| **SIRT (`diffct`)** | Iterative | — | Row/column-normalized SIRT on matched `diffct` cone-beam projector | `python -m KatNet.baseline.recon_sirt` |
| **CGLS (`diffct`)** | Iterative (1–N GPUs) | — | Padded-grid conjugate-gradient least squares with `torchrun` multi-GPU | `python -m KatNet.baseline.recon_cgls` |
| **PWLS-Huber (`diffct`)** | Model-based iterative (1 GPU) | — | Penalized weighted least squares with a 3-D Huber edge-preserving prior (Thibault 2007), SQS-preconditioned conjugate gradient, WFBP warm start | `python -m KatNet.baseline.recon_pwls_huber` |

Also available as Python functions in [`KatNet/baseline/recon_circular_fdk.py`](KatNet/baseline/recon_circular_fdk.py): full-scan **circular FDK** for simulated circular orbits, and helical **Parker short-scan FDK** (pass `gamma_m_deg=fan_half_angle_deg(geometry)` for clinical scanners).

**Bone beam-hardening correction** ([`KatNet/correction/beam_hardening.py`](KatNet/correction/beam_hardening.py)): a two-pass correction for water-precorrected data, after Joseph and Spital (1978). The first pass segments bone and forward-projects it with `diffct`, a 120 kVp spectrum and NIST attenuation lookup table corrects every line integral, and the second pass reconstructs again (WFBP in `python -m KatNet.correction.beam_hardening`). The spectrum is a generic stand-in, so on clinical data the correction is approximate.

**Flying focal spot and HU scale per method.** Only Katsevich, SIRT, CGLS, and PWLS-Huber model the flying focal spot; the other methods treat the scan as one nominal helix. All methods reconstruct physical linear attenuation ($\mathrm{mm}^{-1}$) directly and use the built-in `hu_factor` conversion natively (an optional post-hoc [two-ROI linear HU calibration](#optional-two-roi-hu-calibration) utility is also provided).

| Method | Flying focal spot | HU |
| :--- | :--- | :--- |
| Katsevich (`recon_kat`, `recon_batch`) | `--ffs nominal` (default) or `--ffs two-helix`; controls `split`, `split-smoothed` | built-in |
| KatNet training | nominal helix | built-in |
| SIRT, CGLS, PWLS-Huber (`diffct`) | each view's source shifted to its focal position (default `--ffs`; `--no-ffs` turns it off) | built-in |
| Helical WFBP, FS-Hybrid, Parker FDK, bone beam-hardening correction | nominal helix | built-in |
| Helical FDK, Rebin+FBP | nominal helix | built-in |

---

## Interactive demos

All three demos run in the browser at **[katnet.musetee.org](https://katnet.musetee.org)** and are bundled as self-contained offline HTML files in `docs/`.

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>3D Clinical CT Equalizer</h3>
      <p>Orbit a 3D torso rendered from public clinical helical CT data with a synchronized native-resolution axial liver slice. Drag the slider to blend continuously from unwindowed Katsevich to the 32-knot KatNet reconstruction and inspect the residual difference.</p>
      <p>
        <a href="https://katnet.musetee.org/3d"><b>Launch live demo →</b></a> ·
        <a href="docs/katnet_3d_cinema_interactive.html">Offline HTML</a>
      </p>
    </td>
    <td width="50%" valign="top">
      <h3>Helical Geometry Playground</h3>
      <p>Explore the exact PI-line interval <code>[s_b(x), s_t(x)]</code>, Tam–Danielsson detector window, and curved vs. flat κ-plane filtering curves on a normalized textbook geometry, with an interactive step-by-step <code>CF1</code>–<code>CF6</code> inspector.</p>
      <p>
        <a href="https://katnet.musetee.org/geometry"><b>Launch live demo →</b></a> ·
        <a href="docs/katnet_geometry_playground.html">Offline HTML</a>
      </p>
    </td>
  </tr>
  <tr>
    <td colspan="2">
      <h3>Gaussian phantom</h3>
      <p>Rotate the <a href="examples/differentiability/synthetic_helix.py">analytic phantom</a> used in the gradient checks. Toggle its three Gaussians to see how each contributes to the signed sum and the linked axial slice.</p>
      <p>
        <a href="https://katnet.musetee.org/phantom"><b>Launch live demo →</b></a> ·
        <a href="docs/katnet_gaussian_phantom.html">Offline HTML</a>
      </p>
    </td>
  </tr>
</table>

---

## Quick start

### 1. Install

```bash
git clone https://github.com/musetee/katnet-ct.git
cd katnet-ct
conda env create -f environment_cuda124.yml   # or environment_cuda128.yml
conda activate katnet
pip install -e .
```

Users who only need the standalone zero-PyTorch `DICOM-CT-PD` reader can still install `pip install -e ./dicom_ct_pd` on its own.

### 2. Get data

The patient study uses the public *Low Dose CT Image and Projection Data* collection (LDCT-and-Projection-data, [doi:10.7937/9NPB-2637](https://doi.org/10.7937/9NPB-2637)) from The Cancer Imaging Archive. Download a case and note the folder containing the projection DICOMs and the folder containing the vendor image DICOMs.

### 3. Reconstruct (analytical & iterative)

```bash
# Exact Katsevich reconstruction of one scan
python -m KatNet.baseline.recon_kat \
  --proj-folder path/to/projection_dicoms \
  --img-folder path/to/image_dicoms \
  --output-dir outputs/kat

# Classical helical FDK baseline (see all options with --help)
python -m KatNet.baseline.recon_fdk --help

# Iterative SIRT or CGLS via diffct on the exact same geometry
python -m KatNet.baseline.recon_sirt \
  --proj-folder path/to/projection_dicoms \
  --img-folder path/to/image_dicoms \
  --output-dir outputs/sirt \
  --iterations 100

# Padded-grid CGLS (single GPU or multi-GPU via torchrun)
python -m KatNet.baseline.recon_cgls \
  --proj-folder path/to/projection_dicoms \
  --img-folder path/to/image_dicoms \
  --output-dir outputs/cgls \
  --max-iterations 50

# Helical WFBP, and PWLS-Huber via diffct (one GPU; on full-rate Siemens
# scans add --projection-downsample-factor 2 to fit in 48 GB)
python -m KatNet.baseline.recon_wfbp \
  --proj-folder path/to/projection_dicoms \
  --img-folder path/to/image_dicoms \
  --output-dir outputs/wfbp
python -m KatNet.baseline.recon_pwls_huber \
  --proj-folder path/to/projection_dicoms \
  --img-folder path/to/image_dicoms \
  --output-dir outputs/pwls_huber

# Frequency-split hybrid of a Katsevich and a WFBP volume on the same grid
python -m KatNet.baseline.fs_hybrid \
  --exact path/to/katsevich_volume --redundant path/to/wfbp_volume \
  --pixel-spacing 0.66 --output outputs/fs_hybrid.tiff

# Two-pass bone beam-hardening correction (WFBP for both passes)
python -m KatNet.correction.beam_hardening \
  --proj-folder path/to/projection_dicoms \
  --img-folder path/to/image_dicoms \
  --output-dir outputs/bhc

# Batch reconstruction across multiple cases and analytical methods
python -m KatNet.baseline.recon_batch --config configs/recon_mayo_2020.yaml
```

Edit the folder paths in [`configs/recon_mayo_2020.yaml`](configs/recon_mayo_2020.yaml) before running the batch command; it runs Katsevich, whose built-in HU conversion is correct.

#### Optional two-ROI HU calibration

All reconstruction backends (including Helical FDK and Rebin+FBP) now recover physical linear attenuation ($\mathrm{mm}^{-1}$) directly and convert to HU via the header `hu_factor` without extra fitting. If you still want to fit an empirical two-ROI affine adjustment (`a · x + b`, one ROI in soft tissue and one in air) against vendor reference images, use the calibration utility below:

```bash
# 1. Raw float TIFF reconstructions (no_hu_calibration: true, save_dicom: false)
python -m KatNet.baseline.recon_batch --config configs/recon_mayo_2020_fdk_rebin.yaml

# 2. Fit a and b on the calibration cases L110 and L114 against the vendor images
python -m KatNet.calibration.hu_calibration --config configs/hu_calibration/fdk_fit.yaml
python -m KatNet.calibration.hu_calibration --config configs/hu_calibration/rebin_fit.yaml

# 3. Apply the fitted factors to the other cases
python -m KatNet.calibration.hu_calibration --config configs/hu_calibration/fdk_apply.yaml
python -m KatNet.calibration.hu_calibration --config configs/hu_calibration/rebin_apply.yaml
```

#### Flying focal spot and geometry calibration

```bash
# Siemens z flying focal spot: reconstruct the two focal-spot helices separately and average
python -m KatNet.baseline.recon_kat \
  --proj-folder path/to/projection_dicoms \
  --img-folder path/to/image_dicoms \
  --output-dir outputs/kat_two_helix --ffs two-helix

# Fit the five geometry offsets of a scanner card once, against vendor images
python -m KatNet.baseline.calibrate_geometry \
  --proj-folder path/to/projection_dicoms \
  --img-folder path/to/image_dicoms \
  --output-dir outputs/geometry_fit \
  --slice-range 72 88
```

The fit writes `<card_id>.csv` with the fitted offsets; copy it over the card's file or pass `--apply`. The built-in Mayo cards are already calibrated. Details: [two-helix reconstruction](docs/ffs_two_helix.md), [geometry calibration and scanner cards](docs/scanner_cards_and_calibration.md#geometry-calibration).

### 4. Run the tests

```bash
pytest
```

---

## Python API

### Module & scanner-card pipeline

```python
from KatNet import KatNet

model = KatNet(filter_name="none").cuda()

reconstruction = model(
    sinogram,
    geometry,
    device="cuda",
    z_chunk_size=4,
)
```

`KatNet` accepts a `learnable_hilbert_window` module in its constructor, so it can be placed inside a larger trainable network. Without one, it executes the exact standard Katsevich reconstruction.

### Per-view trajectory functional API

For custom or synthetic cone-beam scans parameterized by per-view frames `(src_pos, det_center, det_u_vec, det_v_vec)` and a detector-surface callback:

```python
import numpy as np
from KatNet import katsevich, helical_trajectory, cylindrical_surface

angles = np.linspace(0.0, 4.0 * np.pi, 1152, endpoint=False)
pitch = 64.0  # mm table feed per turn
traj = helical_trajectory(angles, pitch * angles / (2.0 * np.pi), sod=570.0, sdd=1040.0)
surface = cylindrical_surface(1040.0)

volume = katsevich(
    sinogram,  # (views, U, V)
    traj,
    (64, 256, 256),
    detector_spacing=(1.0, 1.0),
    voxel_spacing=0.5,
    detector_surface=surface,
    pitch=pitch,
    window="shepp-logan",
)
```

KatNet's per-view trajectory and detector-surface interface (`KatNet.katsevich`, `KatNet.trajectory`) is an independent analytical Katsevich implementation **API-compatible with `diffct` v2 trajectory and detector-surface conventions** (duck-typed tuples and callables; `diffct` is not required as a dependency for analytical Katsevich reconstruction), **not derived from `diffct`** (whereas the iterative SIRT, CGLS, and PWLS-Huber baselines optionally invoke `diffct` as an external cone-beam projector library). Legacy `import katnet_diffct` remains supported via a deprecation shim that re-exports to `KatNet`.

Loading scans, the functional API, logging, and command-line utilities are documented in the [package guide](KatNet/README.md).

Training and evaluation of the 32-knot learnable window share a single entry point. The two configurations below reproduce the patient study in the paper (10 training, 4 validation, and 10 test patients from the LDCT2020 Liver subset; CUDA GPU required):

```bash
# Train the 32-knot Hilbert window
python -m KatNet.train.train --config configs/cfg_train_infer/01_train_liver.yaml

# Evaluate the trained window on the hold-out test patients
python -m KatNet.train.train --config configs/cfg_train_infer/02_infer_liver.yaml
```

See the [training guide](KatNet/train/README.md) for the modules behind it.

---

## Repository map

| Path | Contents |
| :--- | :--- |
| [`KatNet/core/`](KatNet/core) | Pure analytical Katsevich kernel (`CF1`–`CF6` filtering, κ-rebinning, frequency windows, Tam–Danielsson masking, and PI-line backprojection) |
| [`KatNet/trajectory.py`](KatNet/trajectory.py), [`KatNet/functional.py`](KatNet/functional.py) | `katsevich()` free function and per-view cone-beam trajectory/surface helpers (independent implementation API-compatible with `diffct` v2 conventions; `diffct` not required) |
| [`KatNet/layers/`](KatNet/layers) | Differentiable `nn.Module` wrappers for `CF1`–`CF6` filtering and chunked PI-line backprojection |
| [`KatNet/train/`](KatNet/train) | Training and inference for the learnable Hilbert window ([guide](KatNet/train/README.md)) |
| [`KatNet/dataset/`](KatNet/dataset) | Compatibility shims over `dicom_ct_pd`, Mayo manifest loaders, and PyTorch two-helix FFS resampling ([scanner cards](KatNet/dataset/scanner_cards/README.md)) |
| [`KatNet/baseline/`](KatNet/baseline) | CLI reconstruction: Katsevich, Helical FDK, Rebin+FBP, WFBP, FS-Hybrid, SIRT, CGLS, PWLS-Huber, batch runs, and centre calibration |
| [`KatNet/calibration/`](KatNet/calibration) | Detector column-centre estimation from measured projections, and the two-ROI HU calibration for Helical FDK and Rebin+FBP |
| [`KatNet/correction/`](KatNet/correction) | Two-pass bone beam-hardening correction with its spectrum and NIST attenuation tables |
| [`dicom_ct_pd/`](dicom_ct_pd) | Standalone pure-NumPy DICOM-CT-PD reader, scanner cards, calibration CSVs, and 3D vector-geometry adapter ([guide](dicom_ct_pd/README.md)) |
| [`docs/scanner_cards_and_calibration.md`](docs/scanner_cards_and_calibration.md) | Geometry calibration, custom scanner cards, and multi-GPU CGLS |
| [`docs/ffs_two_helix.md`](docs/ffs_two_helix.md) | Flying focal spot as two interleaved helices (`--ffs two-helix`) |

## Scope of this release

See the [change log](CHANGELOG.md) for the CF4 filter loader, derivative checks, chunked WFBP and evaluation examples.

- **Included:** the differentiable reconstruction framework, the 32-knot learnable-window trainer with patient-study configs, all analytical and `diffct` iterative baselines listed above, the bone beam-hardening correction, flying-focal-spot reconstruction, geometry and HU calibration, and scanner cards for public Mayo Clinic data (Siemens Definition Flash and GE Discovery CT750).
- **Not included:** scanner-specific settings and data of the photon-counting CT phantom study.

## License and attribution

Released under the **Apache License 2.0**; see [LICENSE](LICENSE) and [NOTICE](NOTICE).

- The DICOM-CT-PD projection-reading utilities in `KatNet/dataset/read_proj.py` (and `dicom_ct_pd`) are adapted from [helix2fan](https://github.com/faebstn96/helix2fan) (Apache-2.0).
- KatNet's per-view trajectory and detector-surface interface (`KatNet.katsevich`, `KatNet.trajectory`) is an independent Katsevich implementation **API-compatible with [diffct](https://github.com/sypsyp97/diffct) v2 trajectory and detector-surface conventions** (duck-typed tuples and callables; `diffct` is not required as a dependency for analytical Katsevich reconstruction), **not derived from `diffct`**. Iterative SIRT, CGLS, and PWLS-Huber baselines optionally invoke [diffct](https://github.com/sypsyp97/diffct) (Apache-2.0) as an external projector library.
- Algorithm reference: [F. Noo et al., *Phys. Med. Biol.* 48(23), 2003](https://iopscience.iop.org/article/10.1088/0031-9155/48/23/001).

## Citation

If you use KatNet in your research, please cite the accompanying manuscript (see also [CITATION.cff](CITATION.cff)):

```bibtex
@article{yang2026katnet,
  author  = {Yang, Z. and Liu, H. and Xu, Q. and Z{\"o}llner, F. G.},
  title   = {KatNet: A Differentiable Katsevich Reconstruction Framework for Real Helical CT Projection Data},
  journal = {Physics in Medicine \& Biology},
  year    = {2026},
  note    = {Submitted}
}
```

The archived software release is deposited on Zenodo (`v0.1.0`: [`10.5281/zenodo.25642920`](https://doi.org/10.5281/zenodo.25642920); concept DOI for all versions: [`10.5281/zenodo.25642919`](https://doi.org/10.5281/zenodo.25642919)).

## Funding

This research is part of the Research Campus M2OLIE, funded by the Federal Ministry of Research, Technology and Space (BMFTR) within the framework "Forschungscampus: public-private partnership for Innovations" under the funding code 13GW0747A.
