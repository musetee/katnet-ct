# Revision update

- Extend the automatic Katsevich filtering grid to cover the detector rows needed for interpolation at PI endpoints when the detector supports the extra curves. Explicit `psi_list` and `psi_samples` settings retain their previous behaviour. The [Gaussian phantom](https://katnet.musetee.org/phantom#slices) uses the updated reconstruction.
- Differentiate a rigid axial shift of the source and detector. This does not enable arbitrary scanner geometry optimisation.
- [Check derivatives](examples/differentiability/README.md) on synthetic projections.
- [Load a 32-knot CF4 window](pretrained/liver_b30f/README.md) from a user-supplied JSON file.
- [Fit conventional windows and evaluate paired errors](benchmarks/README.md) using user-supplied data or a synthetic example.
- [Reconstruct helical WFBP in chunks](KatNet/baseline/wfbp_lowmem.py) using host storage for intermediate arrays. GPU memory use depends on the scan and chunk sizes.

## CPU checks

From the repository root in the KatNet environment with pytest installed, run

```bash
pip install -e .
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m benchmarks.example
python -m pytest -q
```

The synthetic checks exercise the implementation. They do not reproduce the clinical or phantom measurements.
