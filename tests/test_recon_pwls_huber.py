"""Tests for the PWLS-Huber solver (KatNet/baseline/recon_pwls_huber.py) on a small exact operator."""
import numpy as np
import pytest

from KatNet.baseline.recon_pwls_huber import (
    _build_synthetic_3d_ray_operator,
    build_parser,
    compute_statistical_weights,
    solve_pwls_huber_numpy,
)

SHAPE = (3, 12, 12)
VIEWS = 12


@pytest.fixture(scope="module")
def operator():
    return _build_synthetic_3d_ray_operator(SHAPE, VIEWS)


def _disc(value=0.02):
    yy, xx = np.mgrid[:SHAPE[1], :SHAPE[2]] - 5.5
    return np.broadcast_to(np.where(np.hypot(yy, xx) < 4.0, value, 0.0), SHAPE).copy()


def test_operator_is_an_exact_adjoint_pair(operator):
    fwd, adj = operator
    rng = np.random.default_rng(1)
    x, y = rng.random(SHAPE), rng.random((VIEWS, SHAPE[0], SHAPE[2]))
    assert np.vdot(fwd(x), y) == pytest.approx(np.vdot(x, adj(y)), rel=1e-12)


def test_statistical_weights():
    sino = np.array([[[0.0, 1.0, 2.0, -1.0]]], dtype=np.float32)
    w = compute_statistical_weights(sino)
    assert w.mean() == pytest.approx(1.0, rel=1e-6)
    assert w[0, 0, 0] == pytest.approx(w[0, 0, 3])          # negative line integrals count as 0
    assert w[0, 0, 0] > w[0, 0, 1] > w[0, 0, 2]              # longer paths, fewer photons, less weight
    assert w[0, 0, 1] / w[0, 0, 0] == pytest.approx(np.exp(-1.0), rel=1e-5)
    np.testing.assert_array_equal(compute_statistical_weights(sino, mode="uniform"), 1.0)


def test_unregularized_solve_fits_noiseless_data(operator):
    fwd, adj = operator
    truth = _disc()
    sino = fwd(truth)
    mu, info = solve_pwls_huber_numpy(fwd, adj, sino, SHAPE, beta=0.0, iterations=40)
    assert info["final_relative_residual"] < 1e-3
    inside = _disc(1.0) > 0
    assert mu[inside].mean() == pytest.approx(0.02, rel=0.02)


def test_huber_prior_lowers_noise_and_objective_decreases(operator):
    fwd, adj = operator
    truth = _disc()
    rng = np.random.default_rng(0)
    sino = fwd(truth) + rng.normal(0.0, 0.01, (VIEWS, SHAPE[0], SHAPE[2]))
    inside = (_disc(1.0) > 0)
    plain, _ = solve_pwls_huber_numpy(fwd, adj, sino, SHAPE, beta=0.0, iterations=30)
    smooth, info = solve_pwls_huber_numpy(fwd, adj, sino, SHAPE, beta=2.0, delta_mm_inv=5e-3, iterations=30)
    history = np.asarray(info["objective_history"])
    assert np.all(np.diff(history) <= 1e-9 * abs(history[0]))
    assert info["monotonic_steps"] == info["iterations_completed"]
    assert smooth[inside].std() < plain[inside].std()
    assert smooth[inside].mean() == pytest.approx(0.02, rel=0.05)


def test_cli_defaults():
    args = build_parser().parse_args(["--proj-folder", "p"])
    assert (args.iterations, args.beta_rel, args.beta, args.weighting, args.warm_start, args.no_ffs) == (
        25, 1e-3, None, "transmission", "wfbp", False)
    assert not build_parser().parse_args(["--proj-folder", "p", "--ffs"]).no_ffs
    assert build_parser().parse_args(["--proj-folder", "p", "--no-ffs"]).no_ffs


def test_signed_span_keeps_descending_axes():
    from KatNet.baseline.recon_pwls_huber import _signed_span
    assert _signed_span(np.array([500.0, 41.0])) == -459.0
    assert _signed_span(np.array([1.0, 3.0])) == 2.0
    assert _signed_span(np.array([2.0])) == 1e-6


def test_warm_start_padding_is_zero_outside_target_fov():
    """Regression: the warm start must not smear the FOV edge ring into the padded solver grid."""
    torch = pytest.importorskip("torch")
    from KatNet.baseline.recon_pwls_huber import _warm_start_on_solver_grid

    step = 1.0
    z_t = np.arange(4, dtype=np.float64)          # target 4 x 6 x 6 voxels at 1 mm
    y_t = np.arange(6, dtype=np.float64) - 2.5
    x_t = np.arange(6, dtype=np.float64) - 2.5
    rng = np.random.default_rng(0)
    x0 = (0.01 + 0.02 * rng.random((4, 6, 6))).astype(np.float32)  # non-zero everywhere, incl. border
    x0[:, 0, :] = x0[:, -1, :] = x0[:, :, 0] = x0[:, :, -1] = 0.04  # bright edge ring

    # Solver grid: same voxel lattice, padded by 3 voxels on every side
    shape = (4 + 6, 6 + 6, 6 + 6)
    center = (0.0, 0.0, 1.5)  # (x, y, z)
    mu = _warm_start_on_solver_grid(x0, z_t, y_t, x_t, shape, center, step, "cpu").numpy()

    inner = mu[3:-3, 3:-3, 3:-3]
    np.testing.assert_allclose(inner, x0, atol=1e-6)  # interior reproduced exactly
    outer = mu.copy()
    outer[3:-3, 3:-3, 3:-3] = 0.0
    # Padding is zero up to float32 grid-coordinate round-off (<= 1e-6 of the edge value one
    # voxel out, exactly 0 further out); ``border`` padding would put the 0.04 edge ring here.
    assert np.abs(outer).max() <= 1e-6 * 0.04
    assert np.count_nonzero(mu[:2]) == np.count_nonzero(mu[-2:]) == 0
    assert np.count_nonzero(mu[:, :2]) == np.count_nonzero(mu[:, :, -2:]) == 0
    assert mu.sum() == pytest.approx(float(x0.sum()), rel=1e-5)  # no spurious attenuation mass


def test_warm_start_padding_handles_descending_z():
    pytest.importorskip("torch")
    from KatNet.baseline.recon_pwls_huber import _warm_start_on_solver_grid

    z_t = np.arange(3, dtype=np.float64)[::-1].copy()  # head-to-foot slice order
    y_t = x_t = np.arange(4, dtype=np.float64) - 1.5
    x0 = np.stack([np.full((4, 4), v, np.float32) for v in (0.01, 0.02, 0.03)])
    mu = _warm_start_on_solver_grid(x0, z_t, y_t, x_t, (5, 6, 6), (0.0, 0.0, 1.0), 1.0, "cpu").numpy()
    # solver z ascends -1..3 -> target slices reversed in the interior, zero outside
    np.testing.assert_allclose(mu[1:4, 1:5, 1:5], x0[::-1], atol=1e-6)
    for sl in (mu[0], mu[4], mu[:, 0], mu[:, :, -1]):
        assert np.abs(sl).max() <= 1e-6 * 0.03
