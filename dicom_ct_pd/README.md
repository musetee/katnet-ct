# dicom-ct-pd

Standalone pure-NumPy DICOM-CT-PD projection/image reader, canonical helical CT
geometry builder, scanner-card calibration profiles, two-helix flying-focal-spot
geometry, and 3D vector-geometry adapter — distributed under the Apache-2.0
license as part of [katnet-ct](https://github.com/musetee/katnet-ct).

**Zero-PyTorch guarantee:** runtime dependencies are strictly `numpy` and
`pydicom` (`tqdm` is optional for progress bars). No `torch`, `diffct`, `scipy`,
or `KatNet` installation is required.

## Install

```bash
pip install -e ./dicom_ct_pd
```

For optional progress bars or tests:

```bash
pip install -e "./dicom_ct_pd[progress,test]"
```

## Quick start

```python
from dicom_ct_pd import (
    build_geometry_dict,
    build_vector_geometry,
    read_dicom,
    read_dicom_img_geometry,
    solver_grid,
)

# 1. Read DICOM-CT-PD projections and vendor image-grid metadata
sinogram, proj_parser = read_dicom(0, 1000, "path/to/projection_dicoms")
img_parser = read_dicom_img_geometry(0, 64, "path/to/image_dicoms")

# 2. Build canonical right-handed helical geometry with the matched scanner card
geom = build_geometry_dict(proj_parser, img_parser, if_reverse_projection_order=True)

# 3. Convert to a padded solver lattice and 3D per-view vector geometry
grid = solver_grid(geom, padded=True)
vec_geom = build_vector_geometry(geom, proj_parser, volume_center=grid.center, apply_ffs=True)

# Export arrays for diffct, ASTRA cone_vec, or TIGRE
src, det, u_axis, v_axis = vec_geom.to_diffct_arrays()
cone_vec = vec_geom.to_astra_cone_vec(voxel_size=grid.step)
tigre_cfg = vec_geom.to_tigre_params()
```

List registered scanner cards and calibration CSV offsets (honoring both
`DICOM_CT_PD_SCANNER_CARD_PLUGINS` and legacy `KATNET_SCANNER_CARD_PLUGINS`):

```bash
python -m dicom_ct_pd.scanner_cards
```

## Layout

```text
dicom_ct_pd/
├── pyproject.toml
├── README.md
├── src/dicom_ct_pd/
│   ├── __init__.py          # Public API exports
│   ├── read_proj.py         # DICOM-CT-PD projection reader & header parser
│   ├── read_img.py          # Vendor CT image reader & LPS/orientation parser
│   ├── geometry.py          # Canonical helical geometry builder
│   ├── ffs_geometry.py      # Pure-NumPy two-helix FFS geometry & ray-cylinder map
│   ├── vector_geometry.py   # 3D vector trajectory, solver_grid, diffct/ASTRA/TIGRE exporters
│   └── scanner_cards/       # Built-in scanner cards, plugin registry & calibration/*.csv
└── tests/
    ├── test_standalone_isolation.py
    └── test_core_contract.py
```

## Tests

```bash
pytest dicom_ct_pd/tests
```
