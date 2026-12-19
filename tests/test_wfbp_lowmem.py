"""Compare chunked WFBP with the reference on synthetic projections."""
import numpy as np
import pytest

from KatNet.baseline.recon_wfbp import ascending_view_order, reconstruct_stierstorfer_wfbp
from KatNet.baseline.wfbp_lowmem import wfbp_reconstruct_lowmem
from test_recon_wfbp import _scan


@pytest.mark.parametrize("window", ["none", "hann"])
@pytest.mark.parametrize("descending", [False, True])
def test_chunked_wfbp(window, descending):
    sino, geom = _scan(descending)
    # Break the cylinder's symmetry so wrong view ordering is detectable.
    sino *= np.linspace(0.7, 1.3, len(sino))[:, None, None]
    ordered, ascending = ascending_view_order(sino, geom)
    expected, coverage = reconstruct_stierstorfer_wfbp(ordered, ascending, window=window)
    assert np.abs(expected).max() > 0
    for rows, depth, angles in [(5, 2, 13), (16, 3, 64)]:
        actual, missing = wfbp_reconstruct_lowmem(
            sino, geom, window=window, row_chunk_size=rows,
            z_chunk_size=depth, theta_chunk_size=angles,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)
        assert missing == coverage


def test_invalid_chunk_size():
    with pytest.raises(ValueError, match="positive"):
        wfbp_reconstruct_lowmem(*_scan(), row_chunk_size=-1)
