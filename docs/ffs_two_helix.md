# Katsevich reconstruction with a flying focal spot: the two helices

This page explains what `recon_kat --ffs two-helix` does and why. For the command itself see
[the calibration guide](scanner_cards_and_calibration.md#flying-focal-spot-in-katsevich-reconstruction).

## One scan, two helices

A scan with a z flying focal spot is still **one** helical scan, not two. But the focal spot of the tube jumps
between two positions from one view to the next. On Mayo 2020 case C002 (Siemens Somatom Definition Flash,
mode `FFSZ`, 11,072 views) the projection headers say:

| Views | Focal spot | z shift `dz` | radius shift `drho` | angle shift `dphi` |
| :--- | :--- | ---: | ---: | ---: |
| even (0, 2, 4, ...) | nominal position | 0 mm | 0 mm | 0.000336 rad |
| odd (1, 3, 5, ...) | shifted | −0.66 mm | +5.45 mm | 0.000333 rad |

So the views lie on two interleaved helices. Both have the same pitch; they differ in radius (595.00 and
600.45 mm) and in where they start along z. Each helix has every second view, 576 per turn instead of 1,152.

Katsevich's formula is exact for a source on one helix. The default reconstruction (`--ffs nominal`) puts all
views on the nominal helix, so every odd view is placed where its source was not: about 0.3 mm off in z at the
isocentre and about 0.9 % off in magnification.

## What `--ffs two-helix` does

1. **Split** the views into the even and the odd ones.
2. **Describe each half as its own helix**: source radius `sod + drho`, start angle shifted by `dphi`, twice the
   angular step, and the image grid moved by the z offset of that helix.
3. **Resample each view** from the physical detector, a cylinder around the *nominal* focus that does not move
   with the focal spot, to a cylinder around the *actual* source. Each new pixel reads the measured value of the
   same ray (bilinear interpolation); a line integral does not depend on where along the ray the detector sits.
4. **Reconstruct each helix** with the unchanged Katsevich pipeline.
5. **Average** the two volumes.

The source positions are the ones `recon_sirt` and `recon_cgls` use for the same scan
(`KatNet.dataset.focal_spot.shifted_source`), so the analytic and the iterative reconstruction describe the same
acquisition.

## The four modes

| `--ffs` | Views | Geometry | Use |
| :--- | :--- | :--- | :--- |
| `nominal` (default) | all on one helix | nominal | scans without a flying focal spot; behaviour before this option |
| `two-helix` | split in two | each half at its focal position, views resampled | scans with an alternating flying focal spot |
| `split` | split in two | nominal | control: what halving the views per turn costs |
| `split-smoothed` | split in two | nominal, views smoothed as the resampling would smooth them, without moving them | control: what the interpolation of `two-helix` alone does to noise and sharpness |

The two controls exist because `two-helix` differs from `nominal` in three ways at once: the geometry, the halved
angular sampling, and the interpolation. Comparing against `split` and `split-smoothed` shows which of the three
caused a difference.

## What stops a run

`two-helix` and `split-smoothed` refuse a scan that does not fit the picture above
(`FocalSpotGeometryError`):

- the offsets are not two (dz, drho) pairs that alternate view by view, or dphi is not nearly constant
  (for example a scan without a flying focal spot: use `nominal`);
- the nominal angle step is not constant, or the table position is not linear in the angle (tolerance 0.1 mm;
  header positions are quantised to 0.01 mm and wander by a few hundredths);
- a detector sample for which no physical data exist (a few edge columns and one edge row, because the detector
  does not follow the source) would be used inside the reconstruction radius.

The log names those samples and the result of the two edge conditions for each helix:

```
Sub-helix 1: 5536 views, dphi 0.000333084 rad, dz -0.66 mm, drho 5.45 mm; no physical data in columns [0, 1, 734, 735] and rows [63]; conditions True / True (radius 190.0 mm)
```

## Limits

- Each helix has half the views per turn; small high-contrast details are sampled more coarsely than on the
  nominal helix.
- The resampling interpolates, which smooths the views slightly.
- Whether `two-helix` is closer to the truth than `nominal` is being tested on a phantom and on C002
  in an interleaved two-helix evaluation. There is no result yet.
- Only the alternating two-position pattern is handled. Negative pitch has not been tested.

Code: [`KatNet/dataset/ffs_helix.py`](../KatNet/dataset/ffs_helix.py); tests:
[`tests/test_ffs_helix.py`](../tests/test_ffs_helix.py).
