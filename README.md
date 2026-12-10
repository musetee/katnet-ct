<h1 align="center">KatNet</h1>

<p align="center">
  <b>Differentiable Katsevich reconstruction for real helical CT projection data</b>
</p>

<p align="center">
  <a href="https://katnet.musetee.org"><img src="https://img.shields.io/badge/demo-katnet.musetee.org-0ea5e9" alt="Live demo"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab" alt="Python 3.11 | 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.5%20%7C%202.7-ee4c2c" alt="PyTorch 2.5 | 2.7">
  <img src="https://img.shields.io/badge/paper-submitted%20to%20PMB-lightgrey" alt="Paper: submitted to Physics in Medicine &amp; Biology">
</p>

<p align="center">
  <a href="#interactive-demos">Demos</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#python-api">Python API</a> ·
  <a href="#repository-map">Repository map</a> ·
  <a href="#citation">Citation</a>
</p>

KatNet is a PyTorch framework that connects measured helical projections, scanner geometry and the vendor image grid in one differentiable pipeline. Every step of the Katsevich reconstruction (`CF1`–`CF6` and the PI-line backprojection) is a PyTorch module, so parameters inside the analytical reconstruction can be optimised directly against reference images.

<p align="center">
  <img src="docs/assets/katnet_3d_cinema.gif" alt="KatNet reconstruction of a public clinical helical CT scan, shown as a 3D volume with a synchronized axial slice" width="96%"/>
</p>

## Highlights

- **One pipeline from projections to images.** Reads DICOM-CT-PD projection data and reconstructs on the vendor image grid, so results can be compared with the vendor images voxel by voxel.
- **Analytical steps stay analytical.** Differentiation (`CF1`), rebinning, Hilbert filtering and backprojection follow the Katsevich algorithm; gradients flow through all of them.
- **A small learnable window.** A frequency-domain apodization window in the Hilbert-filtering step (`CF4`, 32 knots in the paper) is learned from reference images and frozen for inference.
- **Baselines on the same geometry.** Helical FDK, single-slice rebinning with filtered backprojection (Rebin+FBP), and SIRT and CGLS through [diffct](https://github.com/sypsyp97/diffct) use the same scanner geometry and output grid.
- **Scanner cards.** Scanner-specific conventions live in small, replaceable profiles; cards for the public Mayo Clinic data are included, and private cards can be loaded as plugins.

## Pipeline

```mermaid
flowchart LR
    P["DICOM-CT-PD<br/>projections"] --> G["Scanner card<br/>and geometry"]
    G --> C12["CF1 differentiation<br/>CF2 length weighting"]
    C12 --> C3["CF3 forward<br/>rebinning"]
    C3 --> C4["CF4 Hilbert filtering<br/>+ learnable window"]
    C4 --> C56["CF5 backward interpolation<br/>CF6 detector weighting"]
    C56 --> B["PI-line<br/>backprojection"]
    B --> V["Volume on the<br/>vendor image grid"]
    style C4 fill:#fff4ed,stroke:#d9480f,stroke-width:2px
```

During training, an image-domain loss against the vendor reference images updates only the window in `CF4`. All other steps keep their analytical form.

## Interactive demos

Both demos run in the browser at **[katnet.musetee.org](https://katnet.musetee.org)** and are also included as single HTML files for offline use.

| Demo | What it shows | Open |
| :--- | :--- | :--- |
| **3D CT viewer** | A 3D volume of a public clinical helical CT scan with a synchronized axial slice; a slider blends between the fixed Katsevich reconstruction and the learned window. | [Live](https://katnet.musetee.org/3d) · [Offline HTML](docs/katnet_3d_cinema_interactive.html) |
| **Helical geometry playground** | Helical trajectory, PI-line interval, Tam–Danielsson window and κ-plane filtering curves on a normalized textbook geometry, with a step-by-step `CF1`–`CF6` inspector. | [Live](https://katnet.musetee.org/geometry) · [Offline HTML](docs/katnet_geometry_playground.html) |

## Quick start

### 1. Install

```bash
git clone https://github.com/musetee/katnet-ct.git
cd katnet-ct
conda env create -f environment_cuda124.yml   # or environment_cuda128.yml
conda activate katnet
pip install -e ./katnet_diffct
```

### 2. Get data

The patient study uses the public *Low Dose CT Image and Projection Data* collection (LDCT-and-Projection-data, [doi:10.7937/9NPB-2637](https://doi.org/10.7937/9NPB-2637)) from The Cancer Imaging Archive. Download a case and note the folder with the projection DICOMs and the folder with the vendor image DICOMs.

### 3. Reconstruct

```bash
# Katsevich reconstruction of one scan
python -m KatNet.baseline.recon_kat \
  --proj-folder path/to/projection_dicoms \
  --img-folder path/to/image_dicoms \
  --output-dir outputs/kat

# Helical FDK on the same scan; see all options with --help
python -m KatNet.baseline.recon_fdk --help

# Several cases and methods from one YAML file
python -m KatNet.baseline.recon_batch --config configs/recon_mayo_2020.yaml
```

Edit the folder paths in [`configs/recon_mayo_2020.yaml`](configs/recon_mayo_2020.yaml) before running the batch command; its `methods` entry selects Katsevich, helical FDK and Rebin+FBP.

### 4. Run the tests

```bash
pytest tests katnet_diffct/tests
```

## Python API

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

`KatNet` accepts a `learnable_hilbert_window` module in its constructor, so it can be placed inside a larger trainable network. Without one it is the standard Katsevich reconstruction. Loading scans, the functional API, logging and the command-line tools are described in the [package guide](KatNet/README.md).

Training and evaluation of the learnable window share one entry point. The two configurations below are those of the patient study in the paper (10 training, 4 validation and 10 test patients of the LDCT2020 Liver subset); a CUDA GPU is required:

```bash
# Train the 32-knot window
python -m KatNet.train.train --config configs/cfg_train_infer/01_train_liver.yaml

# Evaluate the trained window on the test patients
python -m KatNet.train.train --config configs/cfg_train_infer/02_infer_liver.yaml
```

See the [training guide](KatNet/train/README.md) for the modules behind it.

## Repository map

| Path | Contents |
| :--- | :--- |
| [`KatNet/layers/`](KatNet/layers) | Differentiable `CF1`–`CF6` filtering and chunked PI-line backprojection |
| [`KatNet/train/`](KatNet/train) | Training and inference for the learnable Hilbert window ([guide](KatNet/train/README.md)) |
| [`KatNet/dataset/`](KatNet/dataset) | DICOM-CT-PD reader, helical geometry and scanner cards ([guide](KatNet/dataset/scanner_cards/README.md)) |
| [`KatNet/baseline/`](KatNet/baseline) | Command-line reconstruction: Katsevich, helical FDK, Rebin+FBP, SIRT, CGLS, batch runs and centre calibration |
| [`KatNet/calibration/`](KatNet/calibration) | Detector column-centre estimation from the projections themselves |
| [`katnet_diffct/`](katnet_diffct) | Standalone Katsevich kernel that follows the `diffct` v2 trajectory conventions ([guide](katnet_diffct/README.md)) |
| [`docs/scanner_cards_and_calibration.md`](docs/scanner_cards_and_calibration.md) | Geometry calibration, writing your own scanner card, multi-GPU CGLS |
| [`docs/ffs_two_helix.md`](docs/ffs_two_helix.md) | Flying focal spot as two interleaved helices (`--ffs two-helix`) |

## Scope of this release

- **Included:** the reconstruction framework, the learnable-window trainer with the configurations of the patient study, the baselines listed above, and scanner cards for the public Mayo Clinic data (Siemens Definition Flash and GE Discovery CT750).
- **Not included:** scanner-specific settings and data of the photon-counting CT phantom study.

## License and attribution

Released under the **Apache License 2.0**; see [LICENSE](LICENSE) and [NOTICE](NOTICE).

- The DICOM-CT-PD projection-reading utilities in `KatNet/dataset/read_proj.py` are adapted from [helix2fan](https://github.com/faebstn96/helix2fan) (Apache-2.0).
- Algorithm reference: [F. Noo et al., *Phys. Med. Biol.* 48(23), 2003](https://iopscience.iop.org/article/10.1088/0031-9155/48/23/001).

## Citation

If you use KatNet in your research, please cite the accompanying manuscript (see also [CITATION.cff](CITATION.cff)):

> Z. Yang, H. Liu, Q. Xu, and F. G. Zöllner, "KatNet: A Differentiable Katsevich Reconstruction Framework for Real Helical CT Projection Data," submitted to *Physics in Medicine & Biology* (2026).

## Funding

This research is part of the Research Campus M2OLIE, funded by the Federal Ministry of Research, Technology and Space (BMFTR) within the framework "Forschungscampus: public-private partnership for Innovations" under the funding code 13GW0747A.
