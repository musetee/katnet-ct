# KatNet

<p align="center">
  <img src="docs/assets/katnet_hero.png" alt="KatNet — Fast High-Pitch Clinical CT Without Trading Fidelity" width="100%"/>
</p>

<p align="center">
  <strong>Fast high-pitch clinical CT without trading away image fidelity.</strong><br/>
  Exact differentiable Katsevich helical CT reconstruction on real clinical scanner projections — tuning just <strong>32 physical filter knots</strong> with <strong>zero neural network layers</strong>.
</p>

| Benchmark | Key Verified Result |
| :--- | :--- |
| **Real Clinical Patients (`n = 10`, Mayo LDCT)** | **−36.9% MAE** (`40.98 → 25.85 HU`), SSIM `0.866 → 0.943`; beats fixed Nuttall (`26.75 HU`) & Blackman (`27.06 HU`) |
| **Real Photon-Counting CT (7 pitches `0.4–1.5`)** | **−70.3% MAE at pitch `1.5`** (`29.81 vs. 100.32 HU` vs. helical FDK) |
| **Analytical Guarantee** | **32 frozen physical frequency knots · 0 black-box neural layers** — exact analytical sequence preserved |

## Method & Verified Payoff

<p align="center">
  <img src="docs/assets/katnet_method_pipeline.png" alt="KatNet differentiable Katsevich pipeline and clinical KPIs" width="100%"/>
</p>

## Real 3D Volumetric Helical CT Showcase

Real 154-slice public clinical helical CT rendered via Fresnel optical ray-marching, showing the 3D `|Recon − Vendor|` high-frequency noise field dissipating as the 32 physical Hilbert-filter knots activate (`38.8 → 22.1 HU` on upper-abdomen axial slice 59/154):

<p align="center">
  <img src="docs/assets/katnet_3d_cinema.gif" alt="KatNet 3D volumetric helical CT Fresnel showcase" width="96%"/>
</p>

## Clinical Liver Lesion & High-Pitch PCCT Comparison

<p align="center">
  <img src="docs/assets/katnet_results_teaser.png" alt="KatNet clinical liver lesion and 7-pitch PCCT comparison" width="100%"/>
</p>

## Interactive 3D Geometry Playground (PI-line & κ-plane)

Explore Katsevich helical cone-beam CT exact geometry directly in your browser (offline single-file HTML, zero external dependencies):
- **[docs/katnet_geometry_playground.html](docs/katnet_geometry_playground.html)** — 360°-rotatable 3D helical trajectory, real-time exact PI-line `[s_b(x), s_t(x)]` bisection solver, synced 3D κ-plane slice & 2D curved/flat detector κ-filtering curves (`w_k(u, ψ)`) inside the Tam–Danielsson window, Katsevich vs horizontal-FDK comparison toggle, and clickable `CF1 → CF3–CF6 → Backprojection` differentiable pipeline.

## Introduction

A PyTorch package implementing the Katsevich algorithm for helical CT.
A good algorithm description is given in [F. Noo et al, Exact helical reconstruction using native cone-beam geometries](https://iopscience.iop.org/article/10.1088/0031-9155/48/23/001).
The differentiable CF1–CF6 and backprojection layers are packaged under
`KatNet.layers`. DICOM-CT-PD reading and geometry construction live under
`KatNet.dataset`, while reconstruction command-line programs live under
`KatNet.baseline`.

Mature learnable-window training and inference, with optional learnable CF1,
live in `KatNet.train`:

```powershell
python -m KatNet.train.train --config configs/cfg_train_infer/01_train.yaml
python -m KatNet.train.train --config configs/cfg_train_infer/02_infer.yaml
```

See [the training package documentation](KatNet/train/README.md).

Baseline commands use module entry points:

```powershell
python -m KatNet.baseline.recon_kat --help
python -m KatNet.baseline.recon_batch --config configs/reconstruction.yaml
python -m KatNet.baseline.recon_fdk --help
python -m KatNet.baseline.recon_sirt --help
```

## CGLS reconstruction with diffct

`KatNet.baseline.recon_cgls` reconstructs a scan with diffct CGLS and the same
calibrated scanner-card geometry. It runs on one GPU, or under `torchrun` on
several GPUs and nodes with one process per GPU (views split across processes):

```powershell
torchrun --nnodes 2 --nproc-per-node 4 --node-rank $NODE_RANK `
  --master-addr $MASTER_ADDR --master-port 29500 `
  -m KatNet.baseline.recon_cgls `
  --proj-folder path/to/projection_dicoms `
  --img-folder path/to/image_dicoms `
  --output-dir outputs/cgls
```

The solver grid covers the whole field of view and the full helix, and the
image grid is cut out of it. CGLS stops when
`||A^T (b - Ax)|| / ||A^T b||` reaches `--tolerance` (default `1e-4`).
The converged least-squares image is noisy; images close to the vendor
reconstruction come after 20-50 iterations (`--max-iterations`).

Both `recon_cgls` and `recon_sirt` (including `--algorithm cgls`) now apply
per-view flying focal spot shifts to the source only; the cylindrical detector
stays around the nominal focal spot. Missing shifts are treated as zero.
Use `--no-ffs` to reproduce nominal-source geometry. Katsevich ignores the shifts
unless asked otherwise, see [the next section](#flying-focal-spot-in-katsevich-reconstruction).
Both iterative entry points default to a solver grid covering the detector FOV
and full helix plus cone, then crop/resample to the requested image grid before
output. `--image-grid` disables padding. To reproduce old `recon_sirt` runs,
use **both** `--no-ffs --image-grid`.

The logged relative data residual is `||b-Ax||/||b||`, not the relative
normal-equation residual `||A^T(b-Ax)||/||A^T b||`. Data residuals are logged
every iteration. Normal-equation residuals require another forward/adjoint pair:
`recon_sirt --check-every 1` logs them every iteration (default: first, every
20, and final iteration); `recon_cgls --check-every` also controls its existing
convergence checks. Padded grids can require substantially more memory.
Do not resume a checkpoint produced with different geometry/grid flags.
`--time-limit` saves the solver volume and `--resume` continues from it.
Resume requires both `cgls_state.npy` and `cgls_state.json` in the same
output directory; omit `--resume` to start a new run.

## Flying focal spot in Katsevich reconstruction

A scan with a z flying focal spot (Siemens `FFSZ`) is one helical scan, but its focal spot jumps between two
positions from view to view, so the even and the odd views lie on two interleaved helices with the same pitch and
a different radius and z start. `--ffs two-helix` splits the views, reconstructs each half with Katsevich at its
true focal position and averages the two volumes; the default `--ffs nominal` puts all views on one helix.

```powershell
python -m KatNet.baseline.recon_kat `
  --proj-folder path/to/projection_dicoms `
  --img-folder path/to/image_dicoms `
  --output-dir outputs/kat_two_helix --ffs two-helix
```

The log shows one `Sub-helix` line per focal position, ending in `conditions True / True`. A scan without an
alternating focal spot stops with `Not a two-position flying focal spot`. How it works, the two control modes
(`split`, `split-smoothed`) and the limits: [docs/ffs_two_helix.md](docs/ffs_two_helix.md).

# Scanner cards

KatNet reads the acquisition geometry from the DICOM-CT-PD projection headers.
Conventions that the headers do not carry, such as the placement of the image
grid, table height, measured detector coordinates, or an HU calibration, are
kept in a *scanner card*. A card is selected from the `Manufacturer` of the
projection files and the `ManufacturerModelName` of the image files
(case-insensitive). The coordinate offsets of each card are kept in its own
[calibration CSV](#geometry-calibration) and apply to every scan of that
scanner.

| Card | Selected for | Notes |
| --- | --- | --- |
| `ge_discovery_ct750_mayo` | `GE` | Validated on the Mayo LDCT data. |
| `siemens_definition_flash_mayo` | `SIEMENS` | Validated on the Mayo LDCT data. |
| `default_dicom_ct_pd` | any other manufacturer | Header values only, no offsets or calibration. |

Details of each card are in
[`KatNet/dataset/scanner_cards`](KatNet/dataset/scanner_cards/README.md).
To list the cards that are registered, including your own (see below):

```powershell
python -m KatNet.dataset.scanner_cards
```

This also prints the calibration offsets of every card and the file they come
from.

## Geometry calibration

Each card reads `calibration/<card_id>.csv` from the folder of its module, for
example
[`ge_discovery_ct750_mayo.csv`](KatNet/dataset/scanner_cards/calibration/ge_discovery_ct750_mayo.csv):

```
parameter,value,note
detector_col_offset,-1.5,measured with KatNet.calibration (commit 99d8758)
detector_row_offset,0,
x_index_offset,1,
y_index_offset,1,
z_index_offset,1.23,"fitted to C001 vendor images with the image-header table feed ..."
```

| Parameter | Meaning | Unchanged |
| --- | --- | --- |
| `detector_col_offset`, `detector_row_offset` | Added to the header `DetectorCentralElement`, in detector columns and rows | 0 |
| `x_index_offset`, `y_index_offset`, `z_index_offset` | Voxel grid `coord = (i - (n - offset) / 2) * spacing + centre`; each step of 1 moves the grid by half a voxel | 1 |

The optional `table_feed_scale` (default 1) scales the table travel of the
projections about the middle of the scan.

All five offsets are required. Only offsets are stored: the resulting
detector and voxel-grid centres depend on each scan's headers, and every
reconstruction logs the offsets it used. To try other values without editing
the file, pass `calibration=GeometryCalibration(...)` to `build_geometry_dict`;
`--detector-cols-center` still replaces the column centre of a single run.

### Table feed

By default the table feed per rotation comes from the axial positions of the
projections. For the Mayo GE and Siemens data these disagree with the vendor
images by about 0.2 %: the GE positions span 13-23 views more than the nominal
feed, and the Siemens feed is about 0.15 % shorter than the image header. Over
a scan this moves the slices along z by up to a few tenths of a millimetre.
These cards therefore set `table_feed_source = "image_header"`: every scan
uses the `TableFeedPerRotation` of its own vendor images, scaling the
projection positions about the middle of the scan, and logs the ratio. Without
that header field the projection feed is kept. `table_feed_scale` in the CSV
multiplies the result.

The z offsets of these two cards were refitted with the header feed. The
earlier manual calibrations, used with the projection feed, are kept next to
them as `<card_id>_legacy_manual_calib.csv`. To reproduce results from before
this change, use that file together with the projection feed, e.g.

```python
from KatNet.dataset.scanner_cards.calibration import read_calibration_csv
from KatNet.dataset.scanner_cards.ge_discovery_ct750 import GEDiscoveryCT750Card

GEDiscoveryCT750Card.table_feed_source = "projection"
calibration = read_calibration_csv(".../ge_discovery_ct750_mayo_legacy_manual_calib.csv")
geometry = build_geometry_dict(proj_parser, img_parser, calibration=calibration)
```

### Fitting the offsets to vendor images

The scanner geometry is fixed, so the offsets of a card can be fitted once, on
one scan with vendor images, and then used for every scan of that scanner:

```powershell
python -m KatNet.baseline.calibrate_geometry `
  --proj-folder path/to/projection_dicoms `
  --img-folder path/to/image_dicoms `
  --output-dir outputs/geometry_fit `
  --slice-range 72 88
```

Starting from the card's CSV, it reconstructs the scan with Katsevich and
searches one offset at a time for the reconstruction that agrees best with the
vendor images (`--objective`, default RMSE in HU inside the field of view): it
brackets the minimum on a grid (half a detector column or row, half a voxel)
and refines it with a parabola, and a second pass repeats this with half the
steps. Each evaluation is one analytic reconstruction, about 20 s for 16
slices, and a fit of all five offsets needs about 30 of them.

The output folder holds `<card_id>.csv` with the fitted offsets, `report.json`
with every evaluation, `search.png` and `comparison.png`. Copy the CSV over the
card's file, or pass `--apply` to write it there directly. `--parameters`
restricts the fit (for example `--parameters detector_col_offset`), `--start`
starts from other values (`--start-neutral` from the header values),
`--initial-step` and `--passes` set the search steps, and `--round-to 0.5`
rounds the result; `convergence.png` shows every offset after each pass.

Several `START STOP` pairs in `--slice-range` fit on segments spread over the
volume (for example `--slice-range 120 128 185 193 250 258`), which keeps the
offsets from adapting to one short stretch of slices. `detector_row_offset`
and `z_index_offset` both move the image along z, so they cannot be told apart
from the images; fit only one of them, e.g. leave the row offset at 0 with
`--parameters detector_col_offset x_index_offset y_index_offset z_index_offset`.

## Using the default card

No action is needed. Data from a scanner without a registered card are
reconstructed with `default_dicom_ct_pd`, and the log says so:

```
No scanner card for manufacturer='...', model='...'; using the generic card default_dicom_ct_pd.
```

The default card is not validated for any particular scanner, so check it on
one scan with vendor images before relying on it:

```powershell
python -m KatNet.baseline.calibrate_geometry `
  --proj-folder path/to/projection_dicoms `
  --img-folder path/to/image_dicoms `
  --output-dir outputs/geometry_fit `
  --slice-range 72 88
```

This fits the five offsets to the vendor images (see
[Fitting the offsets](#fitting-the-offsets-to-vendor-images)) and reports how
much they improve on the header values. If the fitted offsets are zero (and 1
for the index offsets), keep using the default card. Otherwise write a card (it
can be a few lines, see below) and put the fitted CSV next to it.

Without vendor images, `KatNet.baseline.calibrate_center` learns the detector
column centre from the projections alone, by data consistency of an iterative
diffct reconstruction; it is much slower and fits only that offset.

## Writing your own card

Write a card when a scanner needs corrections that the headers do not provide,
for example detector or voxel-grid offsets, measured detector-coordinate
tables, a different image placement, or an HU calibration. Subclass
`DefaultDicomCtPdCard` and override only what differs:

```python
# my_cards/my_scanner.py
from dataclasses import replace
from pathlib import Path

import numpy as np

from KatNet.dataset.scanner_cards import DefaultDicomCtPdCard, register_scanner_card

CALIBRATION_DIR = Path(__file__).resolve().parent / "calibration"


class MyScannerCard(DefaultDicomCtPdCard):
    card_id = "my_scanner"
    scanner_name = "My CT scanner"
    manufacturers = ("MY VENDOR",)       # Manufacturer (0008,0070) of the projection files
    model_aliases = ("My CT 1000",)      # ManufacturerModelName (0008,1090) of the image files

    def build_detector_coordinates(self, context):
        uniform = super().build_detector_coordinates(context)
        rows = np.loadtxt(CALIBRATION_DIR / "row_coords.txt")
        # apply the row offset of calibration/my_scanner.csv to the table too
        rows = rows - context.calibration.detector_row_offset * uniform.row_spacing
        return replace(uniform, row_coords=rows)


register_scanner_card(MyScannerCard())
```

Put its offsets in `my_cards/calibration/my_scanner.csv`, in the format of
[Geometry calibration](#geometry-calibration); copy
`default_dicom_ct_pd.csv` to start from unchanged values. Other hooks are `build_trajectory` (measured source angles and table
positions), `image_placement` (image centre, table height, HU factor), and
`flip_x_for_negative_pitch`; see
[`base.py`](KatNet/dataset/scanner_cards/base.py). Replacement detector
coordinates must use the units and orientation of the uniform coordinates
returned by `super().build_detector_coordinates(context)`: millimetres for
rows and radians for columns.

If your manufacturer already has a built-in card (for example another
`SIEMENS` scanner), set `model_aliases`: with several cards for one
manufacturer, the model name in the image headers decides, and an unknown
model raises an error instead of guessing.

Fit and validate a new card the same way as the default card, with
`calibrate_geometry` against vendor images.

## Loading your card

A card is active once its module has been imported. In your own scripts,
import it before using KatNet:

```python
import my_cards.my_scanner  # noqa: F401  registers MyScannerCard
```

To use it with the KatNet command-line programs, set
`KATNET_SCANNER_CARD_PLUGINS` to the path of the card file. The card can be
stored anywhere, also outside the KatNet folder:

```powershell
$env:KATNET_SCANNER_CARD_PLUGINS = "D:\private\my_cards\my_scanner.py"
python -m KatNet.dataset.scanner_cards    # should list my_scanner
python -m KatNet.baseline.recon_kat --proj-folder ... --img-folder ...
```

Separate several cards with commas. A file is loaded on its own, so it must
use absolute imports (`from KatNet... import ...`), as in the example above.
An entry without `.py` is treated as a module name instead (for example
`my_cards.my_scanner`), which must then be importable, e.g. through
`PYTHONPATH`.

## Keeping calibration private

Cards are registered from outside the package, so calibration data that
cannot be published never has to be committed to KatNet. Keep the card and
its calibration files in a separate private repository and install KatNet as
a dependency:

```
my_private_project/
├── my_cards/
│   ├── __init__.py
│   ├── my_scanner.py
│   └── calibration/
│       ├── my_scanner.csv
│       └── row_coords.txt
└── configs/
```

KatNet can then be updated without touching the private card.

# Common error

```
  File "...\KatNet\layers\backprojection.py", line 193, in forward
    lambda_start_idx, lambda_end_idx, index_theta = find_lambda_range_by_pi_line(x, y, z_chunk, geometry.pitch_per_turn_orig / (2 * torch.pi * geometry.sod), geometry.sod, delta_s=geometry.delta_s, lambda_0=geometry.lambda_0, theta_all=lambdas_t + geometry.lambda_0, total_projs=geometry.total_projs, margin=1, )
                                                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "...\KatNet\layers\backprojection.py", line 350, in find_lambda_range_by_pi_line
    raise ValueError("theta range for index_theta must have at least 2 elements, wrong z slices selection")
ValueError: theta range for index_theta must have at least 2 elements, wrong z slices selection
```

reason: 

the reconstruction z chunk range doesn't match the source z positions of the projections

possible reason can be wrongly set of the gantry z begin, or slice thickness, or missing projections (for example failed downloading of projections therefore only a few projections available)

## License & Third-Party Attribution

KatNet is released under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

- DICOM-CT-PD projection-reading utilities in `KatNet/dataset/read_proj.py` are adapted from [helix2fan](https://github.com/faebstn96/helix2fan) (Apache-2.0).
- Optional iterative baselines (`recon_cgls`, `recon_sirt`) interface with external `diffct` when installed separately.

## Citation & Funding

If you use KatNet in your research, please cite [CITATION.cff](CITATION.cff):

> Z. Yang, H. Liu, Q. Xu, and F. G. Zöllner, *"KatNet: A Differentiable Katsevich Reconstruction Framework for Real Helical CT Projection Data,"* submitted to *Physics in Medicine & Biology* (2026).

This research is part of the Research Campus M2OLIE, funded by the Federal Ministry of Research, Technology and Space (BMFTR) under grant **13GW0747A**.
