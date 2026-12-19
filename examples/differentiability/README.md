# Synthetic derivative checks

Run from the repository root with PyTorch, NumPy and pytest installed in the
KatNet environment.

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests/test_derivatives.py
```

The example integrates synthetic Gaussian blobs along rays and holds the
resulting projections fixed while perturbing reconstruction parameters.
All checks use CPU float64. No scans, trained weights or network access are required.

- Compare the projection adjoint with the forward operator by a dot product.
- Check all 32 raw CF4 knots at zero initialization against central differences.
- Perturb the reconstruction grid and the rigid source–detector pair separately
  along the axis. Their derivatives should have opposite signs.
- Confirm that angles, pitch and the tested detector and voxel spacings remain
  disconnected from autograd.

These are local regression checks on a small synthetic fixture at a single step
size (0.0001 mm for axial shifts and 0.0001 for raw knots). A negligible derivative
can pass by absolute tolerance. The checks do not establish nonzero sensitivity
for every knot or differentiability at interpolation boundaries.
