![KatNet — Helical CT reconstruction. A helical source trajectory, rays in a κ-plane and their trace on a curved detector.](docs/assets/katnet-cover.png)

**Reconstruct helical CT directly from DICOM-CT-PD projections.** Compare seven reconstruction methods and one frequency-split hybrid without training. KatNet reads the voxel grid from the matching image headers.

## Reconstruction methods

[**Open the interactive gallery ↗**<br>
![Ten reconstructions of the same Mayo 2020 chest CT slice alongside the scanner reference. The three iterative methods are shown with both diffct and CTorch.](docs/assets/reconstruction-gallery.png)](https://katnet.musetee.org/gallery)

| Approach | Methods | Guide |
| --- | --- | --- |
| Analytical | Katsevich, CB-SSRB + FBP, helical FDK, WFBP | [Run all four](docs/reconstruction.md#analytical-reconstruction) |
| Iterative | SIRT, CGLS, PWLS-Huber (CUDA, diffct or CTorch) | [Run a solver](docs/reconstruction.md#iterative-reconstruction) |
| Fusion | FS-Hybrid (Katsevich + WFBP) | [Fuse volumes](docs/reconstruction.md#frequency-fusion) |

[Run all three iterative solvers](docs/reconstruction.md#iterative-reconstruction) with `--backend diffct` (default) or `--backend ctorch`.
For CTorch, [request access](https://github.com/JHU-AIAI-Shared/AIAI-CTorch#request-access) and install version 2.0.0 separately with matching CUDA and PyTorch. Use one GPU and a curved detector. SIRT and CGLS still need the `[diffct]` extra for their solvers.

To try KatNet without training, [load the pretrained liver window](#use-the-pretrained-liver-window).

### Runtime on one RTX A6000

We report **ms per slice** by dividing the full-volume reconstruction time by the slice count. Timings exclude warm-up and file I/O.

**Analytical methods and KatNet**

- **Mayo chest** shows one timed run on the 314-slice full-dose scan in the gallery.
- **Catphan PCCT** (pitch 1.0, 381 slices) and **Mayo liver** (205 slices) show the mean ± SD of three runs per scan with an optimized research build.

| Method | Mayo chest<br><sub>ms/slice</sub> | PCCT<br><sub>ms/slice</sub> | Mayo liver<br><sub>ms/slice</sub> |
| --- | ---: | ---: | ---: |
| Katsevich (no window) | 115.66 | 128.57 ± 0.21 | 190.71 ± 0.21 |
| KatNet (learned window) | — | 128.76 ± 0.01 | 190.91 ± 0.12 |
| CB-SSRB + FBP | 96.52 | 248.82 ± 0.59 | 195.95 ± 0.19 |
| Helical FDK | 100.46 | 136.30 ± 0.15 | 168.75 ± 0.47 |
| WFBP (Ram-Lak) | 481.83 | 382.04 ± 0.14 | 765.16 ± 0.33 |
| WFBP (Hann) | — | 382.11 ± 0.03 | 765.28 ± 0.08 |

A dash marks a setting we did not time.

**Iterative methods**

We timed each solver once per backend on the same Mayo chest scan. Both PWLS-Huber times include the same WFBP initialization.

| Solver (steps) | diffct (Siddon)<br><sub>ms/slice</sub> | CTorch (ray-driven)<br><sub>ms/slice</sub> |
| --- | ---: | ---: |
| CGLS (30) | 1,299 | 3,036 |
| SIRT (100) | 4,431 | 10,136 |
| PWLS-Huber (25) | 1,471 | 2,799 |

- **diffct 2.5.4** · [GitHub](https://github.com/sypsyp97/diffct) · [Software DOI](https://doi.org/10.5281/zenodo.14999333) · [Sun et al. (2026)](https://doi.org/10.20944/preprints202605.1446.v2)
- **CTorch 2.0.0** · [GitHub](https://github.com/JHU-AIAI-Shared/AIAI-CTorch) · [Jiang, Gang and Stayman (2025)](https://arxiv.org/abs/2503.16741)

CTorch also offers a separable footprint (SF) projector. The timings above use its ray-driven projector and adjoint.

The analytical timings above were measured with the prior research build; equivalent opt-in acceleration (`accelerated=True` / `--accelerated`) is available for Katsevich, KatNet, helical FDK and WFBP ([usage and precision notes](docs/reconstruction.md#opt-in-accelerated-analytical-reconstruction)).

## Quick start

Install from source with Python 3.11 or 3.12. The synthetic example runs on a CPU.

```bash
git clone https://github.com/musetee/katnet-ct.git
cd katnet-ct
python -m pip install -e .
python docs/phantom_gallery.py
```

The [CPU example](docs/phantom_gallery.py) saves a [synthetic rod phantom comparison](docs/assets/phantom-gallery.png) to `outputs/phantom/gallery.png`.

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

**Liver CT · [Mayo Clinic LDCT 2020](https://doi.org/10.7937/9NPB-2637)**

The top row compares three analytical reconstructions and KatNet with the vendor image of the same slice. The next two rows show the boxed region and its signed error map (reconstruction − vendor, ±200 HU).

![Liver CT with the vendor reference, Katsevich, helical FDK, rebinning plus FBP and KatNet. Each reconstruction is shown with a magnified detail and its error map.](docs/assets/gallery_analytical_liver.png)

<details>
<summary>Chest CT · Compare Katsevich, SIRT and CGLS</summary>

The same chest scan was reconstructed on a common voxel grid using Katsevich, 100 SIRT iterations and 30 CGLS iterations.

![Chest CT with the vendor image and three reconstructions, magnified lung vessel details and signed differences from the vendor image.](docs/assets/gallery_iterative_chest.png)

</details>

<details>
<summary>Data source and acknowledgements</summary>

McCollough, C., Chen, B., Holmes III, D., Duan, X., Yu, Z., Yu, L., Leng, S., Fletcher, J. (2020). *Low Dose CT Image and Projection Data (LDCT-and-Projection-data)* (Version 8) [dataset]. The Cancer Imaging Archive. DOI [10.7937/9NPB-2637](https://doi.org/10.7937/9NPB-2637).

The gallery and pipeline use [public Mayo Clinic chest and liver data](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We processed the measured projections to produce the sinograms, reconstructions and comparisons with the vendor images. The National Institute of Biomedical Imaging and Bioengineering supported the collection through grants EB017095 and EB017185 (PI Cynthia McCollough).

</details>

## Katsevich pipeline

We reconstructed the [same liver slice as in the gallery](#reconstruction-gallery) from the full-dose Mayo Clinic projections.

![A measured Mayo Clinic liver sinogram, the same detector row after CF1–CF6 filtering, and the unwindowed Katsevich reconstruction of the gallery slice.](docs/assets/katsevich-pipeline.png)

Both sinograms show one central detector row over one rotation. Backprojection uses the rows and views required for each voxel. [How to read the panels](docs/reconstruction.md#reading-the-katsevich-pipeline)

### Use the pretrained liver window

KatNet applies a shared [32-knot window](pretrained/liver_b30f/window.json) to the Katsevich Hilbert filter at CF4. We trained it on Mayo Clinic liver projections using B30f images as references.

After [installing from source](#quick-start), run this Python example from the repository root.

```python
from KatNet import KatNet
from pretrained.liver_b30f import load_window

window = load_window("pretrained/liver_b30f/window.json")
model = KatNet(learnable_hilbert_window=window).eval()
```

To train a new window, KatNet backpropagates the image-domain loss through the reconstruction to the 32 parameters.

[Reconstruct a DICOM-CT-PD scan with this window](pretrained/liver_b30f/#reconstruct-a-slice) · [Train your own window](KatNet/train/README.md) · [Check gradients](examples/differentiability/) · [Python API](KatNet/README.md#python-api)

## Citation and license

Please cite the [KatNet manuscript](CITATION.cff) and the [archived software](https://doi.org/10.5281/zenodo.25642919).
KatNet is released under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution, including the DICOM-CT-PD reader adapted from [helix2fan](https://github.com/faebstn96/helix2fan).

## Funding

This research is part of the Research Campus M2OLIE, funded by the Federal Ministry of Research, Technology and Space (BMFTR) within the framework "Forschungscampus: public-private partnership for Innovations" under the funding code 13GW0747A.
