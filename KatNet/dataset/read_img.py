"""Compatibility shim re-exporting ``dicom_ct_pd.read_img``."""

import numpy as np

from KatNet._dicom_ct_pd import ensure_dicom_ct_pd_importable

ensure_dicom_ct_pd_importable()

from dicom_ct_pd.read_img import (  # noqa: E402, F401
    ImageDicomParser,
    _resolve_count_img,
    _validate_uniform_monotonic_z_positions,
    extract_dicom_datahead_to_img_parser,
    read_dicom_img,
    read_dicom_img_geometry,
)
from dicom_ct_pd.read_img import __all__  # noqa: E402, F401


def plot_gray_image_2d(
    image_2d: np.ndarray,
    title: str = "2D Gray Image",
    vmin: float | None = None,
    vmax: float | None = None,
    figsize: tuple[float, float] = (6, 6),
    save_path: str | None = None,
    show: bool = True,
):
    """Plot a 2D image using grayscale colormap."""
    import matplotlib.pyplot as plt

    image_2d = np.asarray(image_2d)
    if image_2d.ndim != 2:
        raise ValueError(f"image_2d must be 2D, got shape {image_2d.shape}")

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(image_2d, cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)
