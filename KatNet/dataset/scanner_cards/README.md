# Scanner cards

The scanner-card implementation and calibration CSVs live in the standalone
pure-NumPy subpackage
[`dicom_ct_pd/src/dicom_ct_pd/scanner_cards/`](../../../dicom_ct_pd/src/dicom_ct_pd/scanner_cards).
`KatNet.dataset.scanner_cards` and `KatNet.dataset.geometry.build_geometry_dict`
re-export those objects directly (sharing the exact same `SCANNER_CARDS`
registry), so no caller or YAML changes are required. Coordinate offsets are
read from `calibration/<card_id>.csv` next to the card's module in
`dicom_ct_pd` (`calibration.py`) and passed to the card as
`context.calibration`; the returned dictionary adds the applied `calibration`.

## Current profiles

| Card | Validated conventions |
| --- | --- |
| `ge_discovery_ct750_mayo` | Uniform helix with the image-header table feed; patient-referenced GE image-centre rules (`s_z = +1`). Calibration: detector column offset `-1.5` (measured with `KatNet.calibration`), grid index offsets `1 / 1 / -0.77` (manual `1 / 1 / -1` in `ge_discovery_ct750_mayo_legacy_manual_calib.csv`). |
| `siemens_definition_flash_mayo` | Uniform helix with the image-header table feed; table-height correction; bore-fixed orientation driven by `(0018,5100) PatientPosition` (`FFS` vs `HFS`) and `(0020,0037) ImageOrientationPatient`. Calibration: no detector offset, grid index offsets `0 / 0 / -0.30` (manual `0 / 0 / 0` in `siemens_definition_flash_mayo_legacy_manual_calib.csv`). |
| `default_dicom_ct_pd` | Fallback for unregistered manufacturers. Uniform helix; detector centre, image grid (`0 / 0 / 0` exact DICOM `ImagePositionPatient` alignment), and HU factor taken from the DICOM headers without offsets. Not validated for a specific scanner. |

These are scanner/**data-convention** profiles. Manual offsets and HU overrides
must not be assumed valid for every dataset from the same hardware model.

`python -m dicom_ct_pd.scanner_cards` (or `python -m KatNet.dataset.scanner_cards`)
lists the registered cards, including plugins named in
`DICOM_CT_PD_SCANNER_CARD_PLUGINS` (or legacy `KATNET_SCANNER_CARD_PLUGINS`).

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

To use such a card with `dicom_ct_pd` or the unchanged KatNet command-line
programs, list it in `DICOM_CT_PD_SCANNER_CARD_PLUGINS` (legacy
`KATNET_SCANNER_CARD_PLUGINS` is also supported) as a comma-separated list of
`.py` file paths or importable module names; it is imported the first time a
card is selected:

```powershell
$env:DICOM_CT_PD_SCANNER_CARD_PLUGINS = "D:\private\my_cards\my_scanner.py"
python -m dicom_ct_pd.scanner_cards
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
