# Reconstruct a helical CT scan

Run the commands below from the [repository root](../README.md#quick-start). Start with the [CPU example](#synthetic-scan) if you do not have a scan. To compare the four analytical methods on your own data, use the [batch command](#analytical-reconstruction).

## DICOM-CT-PD input

Use one helical projection series and the corresponding reconstructed image series. The projections supply the measurements. The image headers define the output grid, including its position and spacing.

| Folder used below | Contents |
| --- | --- |
| `data/projections` | DICOM-CT-PD projection files from one acquisition |
| `data/images` | Image DICOMs from one matching reconstruction series |

The [Mayo Clinic collection on TCIA](https://doi.org/10.7937/9NPB-2637) includes both types of data. KatNet provides scanner cards for the Siemens Definition Flash and GE Discovery CT750 HD acquisitions in this collection. A scanner card defines how KatNet interprets the geometry in the headers. For another scanner, [check the geometry conventions](scanner_cards_and_calibration.md#scanner-cards) before comparing images.

For the projection reader alone, run `python -m pip install -e ./dicom_ct_pd`. The [reader guide](../dicom_ct_pd/README.md) shows how to obtain the sinogram and geometry using NumPy and pydicom.

## Analytical reconstruction

One batch loads the scan once and runs the requested methods on the same image grid. This batch requires CUDA for Katsevich. See the [CUDA 12.4](../environment_cuda124.yml) and [CUDA 12.8](../environment_cuda128.yml) environments for installation options.

Save the following as `scan.yaml`. Change the two input paths to your series folders.

```yaml
defaults:
  methods: [katsevich, rebin, fdk, wfbp]
  output_dir: outputs/comparison
  device: cuda:0
  filter_name: none
  save_dicom: false
cases:
  - case_name: scan
    proj_folder: data/projections
    img_folder: data/images
    dicom_subfolder: scan
```

Check the configuration with `--dry-run`, then run the reconstruction. The dry run validates settings only. It does not read the scan.

```bash
python -m KatNet.baseline.recon_batch \
  --config scan.yaml --dry-run
python -m KatNet.baseline.recon_batch \
  --config scan.yaml
```

Each result is a float32 TIFF stack at `outputs/comparison/<folder>/scan/reconstruction.tiff`. The example uses the header conversion to Hounsfield units (HU).

| Method | Folder | Computation with `filter_name: none` |
| --- | --- | --- |
| [Katsevich](../KatNet/baseline/recon_kat.py) | `kat` | Hilbert filtering without apodization and voxel-specific PI-line backprojection |
| [CB-SSRB + FBP](../KatNet/baseline/recon_rebin_fanbeam_curved.py) | `rebin` | Cone-beam single-slice rebinning followed by curved fan-beam FBP |
| [Helical FDK](../KatNet/baseline/recon_fdk.py) | `fdk` | Rebinning to a flat detector and FDK over a sliding full turn |
| [WFBP](../KatNet/baseline/recon_wfbp.py) | `wfbp` | Weighted filtered backprojection using redundant measurements across half-turns |

Here `none` disables the optional window. CB-SSRB + FBP, helical FDK and WFBP still use Ram-Lak. The standalone WFBP command defaults to Shepp–Logan, so use `--filter-name none` to match this batch.

For a smaller output, add `slice_range: [51, 60]` under `defaults` if the scan has at least 60 slices. The [slice range](../KatNet/baseline/recon_batch_slice_range.md) is one-based and inclusive. Use a fresh output directory when changing the range or filtering settings.

### Opt-in accelerated analytical reconstruction

Katsevich, KatNet, helical FDK and WFBP preserve their default numerical paths (`accelerated=False`). To enable the opt-in support-preserving acceleration, pass `accelerated=True` in Python, `--accelerated` on the standalone CLI (`recon_kat`, `recon_fdk`, `recon_wfbp`), or `accelerated: true` under `defaults` in `recon_batch` YAML.

- **Katsevich and KatNet** (`KatNet`, `katsevich_reconstruct_pipeline`, `katsevich`, `KatNet.baseline.recon_kat`): skip z-slices whose exact PI-line interval does not overlap the active view subchunk, hoist z-independent transverse detector coordinates, avoid duplicating detector planes across slices in `grid_sample`, and preserve autograd through projections, learned windows and axial offsets. Unsupported configurations (such as `lambda_range_method="approx_pi_line"` or `"td_window"`, or a custom `backproject_fn`) fall back explicitly to the standard unpruned loop.
- **PI-line angular step precision**: in the opt-in PI-line path, the Voronoi angular cell width is taken directly from the original high-precision increment `abs(float(delta_s))` instead of subtracting two adjacent float32 stored view angles. At large cumulative angles this avoids float32 ULP step quantization across z-chunk origins; default `accelerated=False` keeps the unmodified baseline behavior.
- **Helical FDK** (`KatNet.baseline.recon_fdk.backproject_helical_fdk`, `recon_fdk`): skips slices outside each view subchunk's sliding 360-degree window and hoists transverse detector coordinates while preserving detector bounds and weights.
- **WFBP** (`KatNet.baseline.recon_wfbp.reconstruct_stierstorfer_wfbp`, `KatNet.baseline.wfbp_lowmem.wfbp_reconstruct_lowmem`, `recon_wfbp`): skips half-turns whose conservative cone-beam axial envelope cannot reach the active z-chunk, preserving both Ram-Lak and Hann filters, Stierstorfer redundancy denominators and missing-coverage accounting. Grids extending to or beyond the source radius fall back explicitly to evaluating all half-turns.

Actual runtime depends on scan dimensions, chunk sizes and hardware; the RTX A6000 table in the README refers to the prior research build.

Reproducible CPU synthetic comparison (`accelerated=False` vs `accelerated=True` across Katsevich, helical FDK and WFBP):

```bash
python - <<'PY'
import torch
from docs.phantom_gallery import scan
from KatNet import katsevich_reconstruct_pipeline
from KatNet.baseline.recon_fdk import backproject_helical_fdk, filter_all_projections
from KatNet.baseline.recon_wfbp import reconstruct_stierstorfer_wfbp

sino, geom, _ = scan()
sino_t = torch.from_numpy(sino)
kat_def = katsevich_reconstruct_pipeline(sino_t, geom, device="cpu", hu_calibration=False, filter_name="none")
kat_acc = katsevich_reconstruct_pipeline(sino_t, geom, device="cpu", hu_calibration=False, filter_name="none", accelerated=True)
flat = filter_all_projections(sino, geom, device=torch.device("cpu"), dtype=torch.float32, filter_name="ram-lak", view_chunk_size=64)
fdk_def = backproject_helical_fdk(*flat, geom, device=torch.device("cpu"), dtype=torch.float32, z_chunk_size=1, view_chunk_size=32)
fdk_acc = backproject_helical_fdk(*flat, geom, device=torch.device("cpu"), dtype=torch.float32, z_chunk_size=1, view_chunk_size=32, accelerated=True)
wfbp_def, mf_def = reconstruct_stierstorfer_wfbp(sino, geom, window="ram-lak", theta_chunk_size=16)
wfbp_acc, mf_acc = reconstruct_stierstorfer_wfbp(sino, geom, window="ram-lak", theta_chunk_size=16, accelerated=True)
print("Katsevich max|diff|:", float((kat_acc - kat_def).abs().max()))
print("Helical FDK max|diff|:", float((fdk_acc - fdk_def).abs().max()))
print("WFBP max|diff|:", float(abs(wfbp_acc - wfbp_def).max()), "missing_frac diff:", abs(mf_acc - mf_def))
PY
```

### Reading the Katsevich pipeline

The [pipeline figure](assets/katsevich-pipeline.png) shows a new reconstruction of the [Mayo Clinic liver slice](../README.md#reconstruction-gallery) using the current code. Both sinograms show row 33 of the 64-row detector over one rotation centered on the slice. The 736 channels run horizontally and the 2,304 views run vertically.

For display, we average the projections within each plot pixel. Reconstruction uses the original samples.

- **Measured projections** span the full range of the binned line integrals, scaled from 0 to 1.
- **Filtered projections** show the output of CF1–CF6 without an apodization window. Blue marks positive values and amber marks negative values. The limits ±1 correspond to the 99.5th percentile of the absolute binned values.
- **Axial reconstruction** uses the required detector rows over each voxel’s PI interval. The display window matches the gallery (−110 to +190 HU).

## Iterative reconstruction

All three commands default to the [diffct](https://github.com/sypsyp97/diffct) CUDA projector. Omit `--backend` or pass `--backend diffct` for the same result. Install the optional solver package from the repository root.

```bash
python -m pip install -e ".[diffct]"

python -m KatNet.baseline.recon_sirt \
  --proj-folder data/projections \
  --img-folder data/images \
  --output-dir outputs/sirt --iterations 20 --backend diffct

python -m KatNet.baseline.recon_cgls \
  --proj-folder data/projections \
  --img-folder data/images \
  --output-dir outputs/cgls --max-iterations 50

python -m KatNet.baseline.recon_pwls_huber \
  --proj-folder data/projections \
  --img-folder data/images \
  --output-dir outputs/pwls --iterations 25
```

These iteration counts illustrate the command syntax. [SIRT](../KatNet/baseline/recon_sirt.py) normalizes projection and voxel updates. [CGLS](../KatNet/baseline/recon_cgls.py) solves a least-squares problem on a padded grid and extracts the requested image grid. [PWLS-Huber](../KatNet/baseline/recon_pwls_huber.py) adds a Huber penalty and starts from WFBP by default.

### Optional CTorch projector

1. Read the upstream [license](https://github.com/JHU-AIAI-Shared/AIAI-CTorch/blob/main/LICENSE.txt), [request access](https://github.com/JHU-AIAI-Shared/AIAI-CTorch#request-access) and follow the authors’ installation instructions for CTorch 2.0.0 with matching CUDA and PyTorch. KatNet does not download or bundle it. Follow the [upstream citation guidance](https://github.com/JHU-AIAI-Shared/AIAI-CTorch#references).
2. Set `--backend ctorch` in any command above and choose a fresh output directory. SIRT and CGLS use the solvers in `.[diffct]` with either projector. PWLS-Huber with CTorch needs only the base KatNet installation and CTorch.
3. Use a single CUDA GPU and a calibrated, uniformly sampled curved detector. The adapter uses the ray-driven forward and adjoint operators. It preserves the solver grid, detector order and WFBP initialization. It raises an error if the requested backend is unavailable.

For a fixed CGLS iteration target, use `recon_sirt --algorithm cgls --iterations 30 --backend ctorch` with the same scan arguments. The standalone CGLS command monitors convergence. Resume with the backend recorded in the checkpoint. Older checkpoints use diffct.

See [CGLS on multiple GPUs](scanner_cards_and_calibration.md#cgls-reconstruction-with-diffct) for distributed diffct runs and resuming from a saved volume.

## Frequency fusion

[FS-Hybrid](../KatNet/baseline/fs_hybrid.py) takes two reconstructed volumes. Use matching slice positions, orientation, dimensions and intensity units. This command uses the two batch outputs. Replace `0.66` with the actual in-plane pixel spacing in millimetres. This implementation assumes square pixels.

```bash
python -m KatNet.baseline.fs_hybrid \
  --exact outputs/comparison/kat/scan/reconstruction.tiff \
  --redundant outputs/comparison/wfbp/scan/reconstruction.tiff \
  --pixel-spacing 0.66 --output outputs/hybrid.tiff
```

By default, the output takes frequencies below 0.10 cycles/mm from Katsevich and above 0.20 cycles/mm from WFBP. A cosine taper blends the two within that interval.

## Synthetic scan

Run `python docs/phantom_gallery.py` to generate `outputs/phantom/gallery.png`. The [example](phantom_gallery.py) computes ray lengths through cylindrical rods, including the obliquity of each detector row. The analytic reference samples the same rods at pixel centres.

The simulated scan has two turns, 420 views per turn and a curved detector with 24 rows and 256 columns. The [synthetic comparison](assets/phantom-gallery.png) shows the central 512 × 512 slice over a 160 mm field of view. All panels use a display range of −800 to +600 HU and the same 20 mm crop. The example uses CPU functions directly, with no DICOM input or training.

The [cover](assets/katnet-cover.png) uses the normalized geometry of the [interactive scanner](https://katnet.musetee.org/geometry). The amber arc marks the PI interval for a point on the rotation axis. The fan of rays lies in a κ-plane and traces a curve on the detector.

The [Gaussian phantom demo](https://katnet.musetee.org/phantom#slices) uses a separate analytic phantom. Move the slice slider to compare the reference, reconstruction and signed difference.

## Further examples

- [Two-helix reconstruction](ffs_two_helix.md) for a flying focal spot and [geometry calibration](scanner_cards_and_calibration.md#geometry-calibration) for scanner offsets.
- [Two-ROI HU calibration](../KatNet/calibration/hu_calibration.py) with [example configurations](../configs/hu_calibration/) and [two-pass beam-hardening correction](../KatNet/correction/beam_hardening.py).
- [Python API](../KatNet/README.md#python-api) for custom trajectories and detector surfaces. The Katsevich implementation accepts diffct-style geometry without requiring the diffct projector.
- [Window training](../KatNet/train/README.md), [loading your own filter parameters](../pretrained/liver_b30f/README.md) and [paired evaluation](../benchmarks/README.md).
- [Katsevich implementation reference](https://doi.org/10.1088/0031-9155/48/23/001) and [release notes](../CHANGELOG.md).
