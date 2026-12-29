# Pretrained liver window for KatNet

[window.json](window.json) contains the shared CF4 filter window trained on full-dose [Mayo Clinic LDCT 2020](https://doi.org/10.7937/9NPB-2637) liver projections with B30f image supervision. Epoch 51 had the lowest validation loss among the 52 epochs considered. The same window was used for the patient and phantom evaluations without retraining.

## Reconstruct a slice

Follow the [source installation instructions](../../README.md#quick-start). Run the example from the repository root, with [one projection series and its matching image series](../../docs/reconstruction.md#dicom-ct-pd-input). KatNet reads the image headers to define the output grid. It needs no reference pixels for inference.

```python
import torch
from KatNet import KatNet
from KatNet.io import load_reconstruction_scan
from pretrained.liver_b30f import load_window

device = "cuda" if torch.cuda.is_available() else "cpu"
window = load_window("pretrained/liver_b30f/window.json")
model = KatNet(learnable_hilbert_window=window).to(device).eval()

scan = load_reconstruction_scan(
    "data/projections", img_folder="data/images", load_reference_images=False
)
sinogram = torch.from_numpy(scan.sinogram)
with torch.inference_mode():
    volume = model(sinogram, scan.geometry, device=device, recon_num=1)
print(volume.shape)
```

This returns the first slice in HU with shape `(1, height, width)`. Remove `recon_num=1` to reconstruct the full volume. The loader reads the whole projection series into host memory in either case.

## Inspect or replace the window

- Call `window.knot_gains()` to inspect the 32 gains from DC to Nyquist. For a detector with `L` columns, `window(2 * L - 1)` gives the gains in FFT order.
- The JSON holds the 32 raw parameters and four settings. `load_window` applies the stored parameterization and freezes the module for inference. To load your own window, pass a JSON file with the same fields.
- Use `KatNet().eval()` for the unwindowed baseline. To fit a new window or resume training, use the [training workflow](../../KatNet/train/README.md). Its checkpoints also carry training state.
