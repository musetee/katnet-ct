[![KatNet — Helical CT reconstruction. Scan schematic around a reconstructed synthetic rod phantom.](docs/assets/katnet-cover.png)](https://katnet.musetee.org/)

**Reconstruct helical CT directly from DICOM-CT-PD projections.** Compare seven reconstruction methods and one frequency-split hybrid without training. KatNet reads the voxel grid from the matching image headers.

[3D viewer](https://katnet.musetee.org/3d) · [Scan geometry](https://katnet.musetee.org/geometry) · [Gaussian phantom](https://katnet.musetee.org/phantom#slices)

## Reconstruction methods

| Approach | Methods | Guide |
| --- | --- | --- |
| Analytical | Katsevich, CB-SSRB + FBP, helical FDK, WFBP | [Run all four](docs/reconstruction.md#analytical-reconstruction) |
| Iterative | SIRT, CGLS, PWLS-Huber (CUDA and diffct) | [Run a solver](docs/reconstruction.md#iterative-reconstruction) |
| Fusion | FS-Hybrid (Katsevich + WFBP) | [Fuse volumes](docs/reconstruction.md#frequency-fusion) |

## Quick start

Install from source with Python 3.11 or 3.12. The synthetic example runs on a CPU.

```bash
git clone https://github.com/musetee/katnet-ct.git
cd katnet-ct
python -m pip install -e .
python docs/phantom_gallery.py
```

The example writes the [gallery](#reconstruction-gallery) to `outputs/phantom/gallery.png`.

### Reconstruct a DICOM-CT-PD scan

With CUDA-enabled PyTorch, run Katsevich on a projection series and its matching image series.

```bash
python -m KatNet.baseline.recon_kat \
  --proj-folder data/projections \
  --img-folder data/images \
  --output-dir outputs/kat \
  --dicom-subfolder volume
```

The result is `outputs/kat/volume.tiff`. The [reconstruction guide](docs/reconstruction.md) covers public data, scanner support and batch runs.
For projection reading alone, install the [standalone DICOM-CT-PD reader](dicom_ct_pd/) without PyTorch.

## Reconstruction gallery

![Synthetic rod phantom and reconstructions from Katsevich, CB-SSRB with FBP, helical FDK, WFBP and FS-Hybrid. The outlined area is enlarged to the right of each slice.](docs/assets/phantom-gallery.png)

The [CPU example](docs/phantom_gallery.py) simulates one scan of a rod phantom. Each panel shows the same slice and a 20 mm detail at −800 to +600 HU. FS-Hybrid combines the low frequencies of Katsevich with the high frequencies of WFBP.

## Katsevich pipeline

![A simulated sinogram, the output of filtering stages CF1–CF6 and the unwindowed Katsevich reconstruction.](docs/assets/katsevich-pipeline.png)

Both sinograms show one detector row over the first turn of the simulation. Each is normalized by its own peak magnitude. Blue and amber indicate positive and negative filtered values, respectively.

### Train a filter window

KatNet can also learn a shared **32-knot window** for the Katsevich Hilbert filter (CF4). PyTorch backpropagates gradients of an image-domain loss through the reconstruction to the window parameters.

[Train and evaluate](KatNet/train/README.md) · [Load your own window](pretrained/liver_b30f/) · [Check gradients](examples/differentiability/) · [Python API](KatNet/README.md#python-api)

## Citation and license

Please cite the [KatNet manuscript](CITATION.cff) and the [archived software](https://doi.org/10.5281/zenodo.25642919).
KatNet is released under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution, including the DICOM-CT-PD reader adapted from [helix2fan](https://github.com/faebstn96/helix2fan).

## Funding

This research is part of the Research Campus M2OLIE, funded by the Federal Ministry of Research, Technology and Space (BMFTR) within the framework "Forschungscampus: public-private partnership for Innovations" under the funding code 13GW0747A.
