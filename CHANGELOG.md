# Revision update

- Differentiate a rigid axial shift of the source and detector. This does not enable arbitrary scanner geometry optimisation.
- [Check derivatives](examples/differentiability/README.md) on synthetic projections.
- [Load a 32-knot CF4 window](pretrained/liver_b30f/README.md) from a user-supplied JSON file.
- [Fit conventional windows and evaluate paired errors](benchmarks/README.md) using user-supplied data or a synthetic example.
- [Reconstruct helical WFBP in chunks](KatNet/baseline/wfbp_lowmem.py) using host storage for intermediate arrays. GPU memory use depends on the scan and chunk sizes.

## CPU checks

From the repository root in the KatNet environment with pytest installed, run

```bash
export PYTHONPATH="$PWD:$PWD/katnet_diffct/src:$PWD/dicom_ct_pd/src"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m benchmarks.example
python -m pytest -q tests katnet_diffct/tests dicom_ct_pd/tests
```

The synthetic checks exercise the implementation. They do not reproduce the clinical or phantom measurements.
