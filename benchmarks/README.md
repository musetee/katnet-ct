# Conventional windows and paired evaluation

Run `python -m benchmarks.example` from the repository root with PyTorch and NumPy.
The toy filter and numeric examples use synthetic data only.

1. Supply `fit_candidates` with a training callback that reconstructs **unclipped** HU for a callable CF4 window, stacked targets and a circular mask (512 pixels in the study). Use a linear reconstruction with a single −1000 HU intercept. The reference implementation directly evaluates all 71 cutoffs per family for clarity. The study accelerated this grid using a reduced SVD basis, so floating-point results can differ. The cosine fit uses three basis images and 300 Adam steps. Both objectives use clipped MSE and SSIM.
2. Freeze the three fitted windows. Use `family_window` to instantiate each one and `patient_mae` to evaluate each validation patient separately against B30f. Pass rows in Blackman, Nuttall, cosine order to `select_validation`. Stop on a rounded tie.
3. For each held-out patient, evaluate the learned and selected conventional windows on identical slices. Pass one row per patient in fixed order to `paired_mae`. Negative values favor the learned window. The percentile 95% interval resamples patients 10,000 times with seed 42. The caller must enforce disjoint splits and complete, aligned slices.
4. For a separate phantom experiment, supply `two_point_calibration` with a dictionary keyed by method and pitch. Each value contains two lists of air and homogeneous-region means, reconstructed first and reference second. Apply the resulting slope and intercept unchanged to the second phantom at the same method and pitch.

## Aggregate table

Pass one row per patient to `cohort_table` in this column order: learned, validation-selected, unit, library Blackman and library Nuttall. It returns Markdown with sample SD, patient win/loss/tie counts and the primary paired interval. Only the last three comparisons receive exact two-sided paired sign-flip tests (absolute mean difference, all sign patterns) and Holm adjustment. The table accepts 2–20 patients to bound enumeration. The example uses fabricated MAEs.
