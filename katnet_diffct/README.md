# katnet-diffct

Differentiable Katsevich helical cone-beam reconstruction built on the
[diffct](https://github.com/sypsyp97/diffct) v2 per-view trajectory and
detector-surface API, distributed under the Apache-2.0 license as part of
[katnet-ct](https://github.com/musetee/katnet-ct).

## Install

```bash
git clone https://github.com/musetee/katnet-ct.git
pip install ./katnet-ct/katnet_diffct
```

The package carries its own `pyproject.toml`: installing the subdirectory
does not install or require the rest of KatNet. Needs Python >= 3.10;
`torch` and `numpy` are resolved by pip. Check the install with:

```bash
python -c "import katnet_diffct; print(katnet_diffct.__version__)"
```

## 📦 What is inside

- `katsevich(sinogram, trajectory, volume_shape, ...)` — free-function exact
  filtered-backprojection reconstruction of a single-helix cone-beam scan,
  differentiable in the sinogram (and through any tensor-valued options it
  consumes). Follows the diffct v2 conventions: `sinogram` is `(views, U, V)`,
  `trajectory` is `(src_pos, det_center, det_u_vec, det_v_vec)`,
  `detector_surface` is a diffct-style `surface(u, v)` local-offset callback
  or a `ParameterizedSurface`, `volume_shape` is `(D, H, W)`.
- Geometry layer: `helical_trajectory` (scanner parameters → v2 trajectory,
  with optional per-view flying-focal-spot source offsets),
  `cylindrical_surface` / `flat_surface` (diffct-style detector callbacks),
  `extract_helix_geometry` (trajectory + surface → Katsevich internals),
  `clinical_ffs_offsets` (consumes the per-view FFS vectors of diffct's
  `ClinicalScan`/`clinical_geometry`).
- Tam–Danielsson window masking and PI-line / approximate PI-line / T-D
  integration intervals, selectable per call.

The diffct package itself is **not** a hard dependency — the geometry types it
defines are duck-typed (any `surface(u, v)` callable, or an object with
`.sampler`/`.parameters` matching `ParameterizedSurface`). Install diffct if
you want its projectors, `read_dicom_ct_pd` or `clinical_geometry` alongside.

## 📂 Layout

```
katnet_diffct/
├── pyproject.toml
├── README.md
├── src/katnet_diffct/
│   ├── geometry.py        # v2 trajectory/surface <-> Katsevich geometry
│   ├── recon.py           # katsevich() free function
│   ├── filtering.py       # CF1 derivative + CF3–CF6 rebin/filter chain
│   ├── rebinning.py       # wk index maps + Tam–Danielsson mask
│   ├── pi_line.py         # PI-line intervals and lambda-range selection
│   ├── backprojection.py  # the Katsevich gather
│   └── windows.py         # CF4 apodization windows
└── tests/
    ├── phantom.py         # analytic cylinder+spheres phantom, exact chords
    ├── test_geometry.py
    └── test_katsevich.py
```

## 🚀 Example

```python
import numpy as np, torch
from katnet_diffct import katsevich, helical_trajectory, cylindrical_surface

views = 1152                       # two turns at 576 views/turn
angles = np.linspace(0, 4 * np.pi, views, endpoint=False)
pitch = 64.0                       # mm table feed per turn
z = pitch * angles / (2 * np.pi)
traj = helical_trajectory(angles, z, sod=570.0, sdd=1040.0)
surface = cylindrical_surface(1040.0)

sino = torch.zeros(views, 736, 64) # measured line integrals here
volume = katsevich(sino, traj, (64, 256, 256),
                   detector_spacing=(1.0, 1.0), voxel_spacing=0.5,
                   detector_surface=surface, pitch=pitch,
                   window="shepp-logan")
```

For data read by diffct's `read_dicom_ct_pd`, pass
`clinical_geometry(scan)`'s `trajectory`, `detector_shape`,
`detector_spacing` and `detector_surface` straight through; on an FFS scan the
per-view source offsets are already inside that trajectory — see
`clinical_ffs_offsets` for the world-frame conversion of the raw vectors.

## 📌 Scope notes (v1)

- Single helix only. The interleaved two-helix (flying focal spot) variant is
  planned as a second function; tracked as a follow-up decision.
- `detector="curve"` is the cylindrical-detector path used by the original
  pipeline; `"flat"` is ported for completeness.
- Not inside: scanner-card readers, private calibration values, proprietary
  scanner content, and the Mayo DICOM loaders (those go upstream).
