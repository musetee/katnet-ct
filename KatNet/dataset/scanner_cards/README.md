# Scanner cards

`KatNet.dataset.geometry.build_geometry_dict` remains the public geometry
builder, with the same arguments and returned dictionary. No caller or YAML
changes are required. It handles common acquisition calculations and delegates
scanner-dependent trajectory, detector, and image-grid conventions to a card.
Coordinate offsets are read from `calibration/<card_id>.csv` next to the card's
module (`calibration.py`) and passed to the card as `context.calibration`; the
returned dictionary adds the applied `calibration`.

## Current profiles

| Card | Validated conventions retained from the original builder |
| --- | --- |
| `ge_discovery_ct750_mayo` | Uniform helix with the image-header table feed; existing GE image-centre rules. Calibration: detector column offset -1.5 (measured with `KatNet.calibration`), grid index offsets 1/1/1.23 (manual 1/1/1 in `ge_discovery_ct750_mayo_legacy_manual_calib.csv`). |
| `siemens_definition_flash_mayo` | Uniform helix with the image-header table feed; table-height correction; pitch-sign-dependent image-z handling. Calibration: no detector offset, grid index offsets 0/0/1.70 (manual 0/0/2 in `siemens_definition_flash_mayo_legacy_manual_calib.csv`). |
| `default_dicom_ct_pd` | Fallback for unregistered manufacturers. Uniform helix; detector centre, image grid, and HU factor taken from the DICOM headers without offsets. Not validated for a specific scanner. |

These are scanner/**data-convention** profiles. Manual offsets and HU overrides
must not be assumed valid for every dataset from the same hardware model.
The existing non-square-grid conventions, half-voxel offsets, array dtypes,
projection reversal, and sign handling are deliberately unchanged. In
particular, the current Definition Flash negative-pitch handling, including
the C095/C246 case convention, is retained.

`python -m KatNet.dataset.scanner_cards` lists the registered cards, including
plugins named in `KATNET_SCANNER_CARD_PLUGINS`.

## Selection

`registry.py` contains the registered cards and the metadata resolver. It
preserves the established manufacturer mappings:

- `GE` selects the GE Mayo profile.
- `SIEMENS` selects the Definition Flash Mayo profile.
- Any other manufacturer selects `default_dicom_ct_pd`, with a warning.

Manufacturer/model matching is case-insensitive and whitespace-normalized.
When a manufacturer has one card, an unrecognized model retains the previous
manufacturer-based selection and logs a warning. This intentionally does not
silently reinterpret `SIEMENS` plus a different model as another profile. When multiple
cards share a manufacturer, an exact normalized model alias must resolve the
ambiguity. Ambiguous metadata raises a descriptive `ValueError`.
The selected card ID, version, and input metadata are logged, without adding
new keys to the returned geometry dictionary.

## External profiles

Profiles that cannot be distributed with this package (for example, cards that
need proprietary detector-calibration tables) can live in a separate package
and register themselves at import time:

```python
from KatNet.dataset.scanner_cards import ScannerCard, register_scanner_card


class MyScannerCard(ScannerCard):
    card_id = "my_scanner"
    ...


register_scanner_card(MyScannerCard())
```

To use such a card with the unchanged KatNet command-line programs, list it in
`KATNET_SCANNER_CARD_PLUGINS` (comma-separated) as a `.py` file path or as an
importable module name; it is imported the first time a card is selected:

```powershell
$env:KATNET_SCANNER_CARD_PLUGINS = "D:\private\my_cards\my_scanner.py"
python -m KatNet.baseline.recon_kat --help
```

A card may override `build_detector_coordinates` to load measured detector
coordinates.

## Adding a profile

1. Add a file with a `ScannerCard` subclass. Declare a stable `card_id`, scanner
   name, manufacturer/model aliases, and version.
2. Implement `image_placement` for image origin, table height, and any explicit
   dataset calibration. Override trajectory/detector construction only when
   the common implementations are unsuitable. Set `table_feed_source = "image_header"`
   when the vendor images use a different table feed than the projection
   positions. Set pitch-dependent x flipping
   explicitly where needed.
3. Add `calibration/<card_id>.csv` next to the module with all five offsets
   (copy `default_dicom_ct_pd.csv`). Measured coordinate tables should apply
   the detector offsets from `context.calibration` as well.
4. Register an instance in `registry.SCANNER_CARDS`, or call
   `register_scanner_card` from an external package. If sharing a manufacturer,
   provide distinct model aliases and test ambiguous metadata.
5. Add reference geometry tests before using the card for reconstruction.

`base.py` contains the shared coordinate formulas and internal immutable
context/result containers. Cards are stateless and do not modify input parsers.

## Regression coverage

Reference geometry tests should cover manufacturer aliases, both pitch signs,
both projection orders, and non-square image grids for each registered card.
