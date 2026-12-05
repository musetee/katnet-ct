# KatNet

**Differentiable exact Katsevich helical CT reconstruction for real clinical scanner projections.**

KatNet maps curved-detector helical projection data and vendor image-grid coordinates into a single PyTorch pipeline (`CF1–CF6` + exact 1-PI backprojection). Analytical differentiation stays fixed while a compact **32-knot physical Hilbert window** is learned via image-domain supervision and frozen during inference — preserving 100% analytical transparency with zero black-box neural layers.

<p align="center">
  <img src="docs/assets/katnet_3d_cinema.gif" alt="KatNet 3D volumetric helical CT showcase (real public clinical volume)" width="96%"/>
</p>

## Interactive Demos

Try live at **[katnet.musetee.org](https://katnet.musetee.org)** (or download either single-file HTML for offline viewing):

- **3D Clinical CT Equalizer** — [Live Demo](https://katnet.musetee.org/3d) · [Offline HTML](docs/katnet_3d_cinema_interactive.html): 60 FPS WebGL 3D glass torso & real public axial CT viewer with live 32-knot Hilbert equalizer blend, laser slice slider, and resizable split view.
- **Helical Geometry Playground** — [Live Demo](https://katnet.musetee.org/geometry) · [Offline HTML](docs/katnet_geometry_playground.html): 3D helical trajectory, exact PI-line `[s_b(x), s_t(x)]` bisection solver, synced κ-plane / Tam–Danielsson window inspector, and clickable `CF1–CF6` pipeline.

## Quick Start

### 1. Environment

```bash
conda env create -f environment_cuda124.yml   # or environment_cuda128.yml
conda activate katnet
pip install -e ./katnet_diffct
```

### 2. Analytical Baselines & Learnable 32-Knot Window

```bash
# Exact Katsevich / helical FDK / SIRT baselines
python -m KatNet.baseline.recon_kat --help
python -m KatNet.baseline.recon_fdk --help
python -m KatNet.baseline.recon_batch --config configs/recon_mayo_2020.yaml

# Train & evaluate the 32-knot Hilbert apodization window
python -m KatNet.train.train --config configs/cfg_train_infer/01_train.yaml
python -m KatNet.train.train --config configs/cfg_train_infer/02_infer.yaml

# Run test suite
pytest tests katnet_diffct/tests
```

## Repository Structure & Documentation

| Path | Contents |
| :--- | :--- |
| `KatNet/layers/` | Differentiable Katsevich `CF1–CF6` filtering and chunked PI-line 3D backprojection |
| `KatNet/train/` | 32-knot learnable Hilbert window training & inference ([docs](KatNet/train/README.md)) |
| `KatNet/dataset/` | DICOM-CT-PD loader, helical geometry, and scanner-card registry ([docs](KatNet/dataset/scanner_cards/README.md)) |
| `katnet_diffct/` | Standalone Apache-2.0 Katsevich kernel compatible with `diffct` v2 trajectories ([docs](katnet_diffct/README.md)) |
| `docs/scanner_cards_and_calibration.md` | Geometry calibration, custom/private scanner cards, multi-GPU CGLS, and troubleshooting |
| `docs/ffs_two_helix.md` | Interleaved two-helix flying-focal-spot (`--ffs two-helix`) geometry guide |

## License & Attribution

Released under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

- DICOM-CT-PD projection-reading utilities in `KatNet/dataset/read_proj.py` are adapted from [helix2fan](https://github.com/faebstn96/helix2fan) (Apache-2.0).
- Algorithm reference: [F. Noo et al., *PMB* 48(23), 2003](https://iopscience.iop.org/article/10.1088/0031-9155/48/23/001).

## Citation & Funding

If you use KatNet in your research, please cite [CITATION.cff](CITATION.cff):

> Z. Yang, H. Liu, Q. Xu, and F. G. Zöllner, *"KatNet: A Differentiable Katsevich Reconstruction Framework for Real Helical CT Projection Data,"* submitted to *Physics in Medicine & Biology* (2026).

This research is part of the Research Campus M2OLIE, funded by the Federal Ministry of Research, Technology and Space (BMFTR) under grant **13GW0747A**.
