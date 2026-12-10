"""Export the fixed window selected for a reconstruction, without GPU work."""
import logging
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)


def window_samples(method, filter_name, geometry, args):
    """Use the same builders and window/FFT lengths as the reconstruction."""
    if method == "katsevich":
        from KatNet.layers.frequency_windows import _build_frequency_window
        length = 2 * len(geometry.cf1_col_coords) - 1
        values = _build_frequency_window(
            filter_name, length, dtype=torch.float32, device=torch.device("cpu")
        ).numpy()
        frequencies = np.fft.fftfreq(length)
        # Keep DC through the highest positive bin; include even-length Nyquist.
        count = length // 2 + 1
        return np.abs(frequencies[:count]) * 2, values[:count], length
    if method == "wfbp":
        from .recon_wfbp import wfbp_window_gain
        length = 1 << max(int(2 * int(geometry.detector_cols) - 1).bit_length(), 4)
        frequencies = np.fft.rfftfreq(length)
        return frequencies * 2, wfbp_window_gain(filter_name, frequencies * 2), length
    from KatNet.layers.fdk_filter_windows import build_frequency_window
    cols = int(geometry.detector_cols)
    if method == "rebin" and getattr(args, "rebinned_sinogram", None):
        from .recon_rebin_fanbeam_curved import load_rebinned_sinogram, orient_sinogram_to_angles_u_z
        cols = orient_sinogram_to_angles_u_z(
            load_rebinned_sinogram(args.rebinned_sinogram), args.sinogram_order
        ).shape[1]
    if method == "fdk":
        full_length = 3 * cols - 2
    elif method == "rebin":
        full_length = max(64, 2 * cols)
    else:
        raise ValueError(f"Unknown reconstruction method: {method}")
    length = 1 << (int(full_length) - 1).bit_length()
    frequencies = np.fft.rfftfreq(length).astype(np.float32)
    if method == "fdk":
        values = build_frequency_window(filter_name, torch.from_numpy(frequencies)).numpy()
    else:
        values = build_frequency_window(filter_name, frequencies)
    return frequencies * 2, values, length


def export_filter_window(method, args, geometry):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frequencies, values, length = window_samples(method, args.filter_name, geometry, args)
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / "filter_window"
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.plot(frequencies, values, linewidth=2, label=str(args.filter_name))
    ax.set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Window gain", xlim=(0, 1))
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    try:
        for suffix in (".png", ".pdf"):
            path = stem.with_suffix(suffix)
            fig.savefig(path, dpi=300)
            logger.info("Applied %s filter window (%s, length=%d): %s",
                        method, args.filter_name, length, path.resolve())
        np.savetxt(stem.with_suffix(".csv"), np.column_stack((frequencies, values)),
                   delimiter=",", header="normalized_frequency,window_gain", comments="")
    finally:
        plt.close(fig)
