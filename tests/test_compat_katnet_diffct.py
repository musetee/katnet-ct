"""Compatibility-shim, deprecation, object-identity, and numerical-parity tests for katnet_diffct."""

from __future__ import annotations

import importlib
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import KatNet
import KatNet.core.backprojection
import KatNet.core.filtering
import KatNet.core.pi_line
import KatNet.core.plan
import KatNet.core.rebinning
import KatNet.core.windows
import KatNet.functional
import KatNet.trajectory

REPO_ROOT = Path(__file__).resolve().parents[1]

LEGACY_SUBMODULES = (
    "plan",
    "filtering",
    "rebinning",
    "pi_line",
    "backprojection",
    "windows",
    "geometry",
    "recon",
)

TOP_LEVEL_PUBLIC_SYMBOLS = (
    "HelixGeometry",
    "KatsevichPlan",
    "clinical_ffs_offsets",
    "cylindrical_surface",
    "extract_helix_geometry",
    "flat_surface",
    "helical_trajectory",
    "katsevich",
)

SUBMODULE_CONTRACT: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "plan",
        "KatNet.core.plan",
        (
            "CF5GatherTable",
            "KatsevichPlan",
            "as_1d_tensor",
            "build_cf5_gather_table",
            "build_hilbert_fft",
            "build_hilbert_matrix",
            "build_td_mask",
            "build_wk_index_map",
            "default_psi_list",
        ),
    ),
    (
        "filtering",
        "KatNet.core.filtering",
        (
            "SlidingFilteredCache",
            "cf1_derivative_curve",
            "cf1_derivative_flat",
            "cf345_filter",
        ),
    ),
    (
        "rebinning",
        "KatNet.core.rebinning",
        (
            "build_td_mask",
            "build_wk_index_map",
        ),
    ),
    (
        "pi_line",
        "KatNet.core.pi_line",
        (
            "ApproximatePiLineWeights",
            "PiLineIndexTheta",
            "estimate_lambda_range",
            "find_lambda_range_by_approximate_pi_line",
            "find_lambda_range_by_pi_line",
            "search_sorted_dec_and_inc_sequence",
        ),
    ),
    (
        "backprojection",
        "KatNet.core.backprojection",
        (
            "backproject_chunk",
            "katsevich_backproject",
        ),
    ),
    (
        "windows",
        "KatNet.core.windows",
        ("build_frequency_window",),
    ),
    (
        "geometry",
        "KatNet.trajectory",
        (
            "HelixGeometry",
            "clinical_ffs_offsets",
            "cylindrical_surface",
            "extract_helix_geometry",
            "flat_surface",
            "helical_trajectory",
        ),
    ),
    (
        "recon",
        "KatNet.functional",
        ("katsevich",),
    ),
)


def _import_or_reload_deprecated(module_name: str):
    """Import (if not cached) and reload a deprecated shim module under pytest.deprecated_call."""
    if module_name not in sys.modules:
        with pytest.deprecated_call(match="katnet_diffct"):
            mod = importlib.import_module(module_name)
    else:
        mod = sys.modules[module_name]
    with pytest.deprecated_call(match="katnet_diffct"):
        return importlib.reload(mod)


def test_legacy_top_level_dir_and_kernel_bridge_deleted():
    assert (REPO_ROOT / "katnet_diffct").exists() is False
    assert (REPO_ROOT / "KatNet" / "_kernel.py").exists() is False


@pytest.mark.parametrize("target", ("katnet_diffct", *LEGACY_SUBMODULES))
def test_fresh_interpreter_deprecation_warnings(tmp_path: Path, target: str):
    if target == "katnet_diffct":
        code = "import katnet_diffct; assert hasattr(katnet_diffct, 'katsevich')"
    else:
        # Silence parent-package warning first so stderr proves the submodule itself warns.
        code = (
            "import warnings\n"
            "with warnings.catch_warnings():\n"
            "    warnings.simplefilter('ignore', DeprecationWarning)\n"
            "    import katnet_diffct\n"
            f"import katnet_diffct.{target} as m\n"
            "assert m.__file__\n"
        )
    proc = subprocess.run(
        [sys.executable, "-W", "default", "-c", code],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"target={target} failed:\n{proc.stderr}"
    assert "DeprecationWarning" in proc.stderr, (
        f"Expected DeprecationWarning when importing {target}, got stderr:\n{proc.stderr}"
    )
    assert "katnet_diffct" in proc.stderr


def test_inprocess_reload_and_symbol_identity():
    shim_root = _import_or_reload_deprecated("katnet_diffct")
    assert isinstance(getattr(shim_root, "__version__", None), str)

    root_public = set(TOP_LEVEL_PUBLIC_SYMBOLS) | {
        s for s in getattr(shim_root, "__all__", ()) if not s.startswith("_")
    }
    for sym in sorted(root_public):
        assert getattr(shim_root, sym) is getattr(KatNet, sym), (
            f"katnet_diffct.{sym} is not KatNet.{sym}"
        )

    assert shim_root.KatsevichPlan is KatNet.core.plan.KatsevichPlan
    assert shim_root.HelixGeometry is KatNet.trajectory.HelixGeometry
    assert shim_root.extract_helix_geometry is KatNet.trajectory.extract_helix_geometry
    assert shim_root.helical_trajectory is KatNet.trajectory.helical_trajectory
    assert shim_root.cylindrical_surface is KatNet.trajectory.cylindrical_surface
    assert shim_root.flat_surface is KatNet.trajectory.flat_surface
    assert shim_root.clinical_ffs_offsets is KatNet.trajectory.clinical_ffs_offsets
    assert shim_root.katsevich is KatNet.functional.katsevich

    for sub_name, target_mod_name, expected_public in SUBMODULE_CONTRACT:
        shim_sub = _import_or_reload_deprecated(f"katnet_diffct.{sub_name}")
        target_mod = importlib.import_module(target_mod_name)
        target_all = tuple(getattr(target_mod, "__all__", ()))
        for req in expected_public:
            assert req in target_all, f"{req} missing from {target_mod_name}.__all__"

        symbols_to_check = (
            set(expected_public)
            | set(target_all)
            | {s for s in getattr(shim_sub, "__all__", ()) if not s.startswith("_")}
        )
        for sym in sorted(symbols_to_check):
            assert hasattr(shim_sub, sym), f"katnet_diffct.{sub_name} missing {sym}"
            assert getattr(shim_sub, sym) is getattr(target_mod, sym), (
                f"katnet_diffct.{sub_name}.{sym} is not {target_mod_name}.{sym}"
            )


def _synthetic_sphere_scan(mode: str, vol_shape: tuple[int, int, int] = (6, 12, 16)):
    sod, sdd = 570.0, 1040.0
    u_cols, v_rows = 48, 8
    du_mm, dv_mm = 14.0, 12.0
    n_views, turns, pitch = 200, 2.0, 64.0
    D, H, W = vol_shape
    dz = dy = dx = 2.0

    angles = -np.pi * turns + np.arange(n_views) * (2.0 * np.pi * turns) / n_views
    delta_s = float(angles[1] - angles[0])
    z_src = pitch * angles / (2.0 * np.pi)
    base_traj = KatNet.helical_trajectory(
        angles, z_src, sod=sod, sdd=sdd, dtype=torch.float32
    )

    src_np = base_traj[0].numpy().astype(np.float64)
    tangent = np.stack([-np.sin(angles), np.cos(angles), np.zeros_like(angles)], axis=1)
    inward = np.stack([-np.cos(angles), -np.sin(angles), np.zeros_like(angles)], axis=1)
    vhat = np.stack([np.zeros_like(angles), np.zeros_like(angles), np.ones_like(angles)], axis=1)
    w_arr = (np.arange(v_rows) + 0.5 - v_rows / 2.0) * dv_mm
    if mode == "curve":
        du = du_mm / sdd
        col_coords = (np.arange(u_cols) + 0.5 - u_cols / 2.0) * du
        G, Wm = np.meshgrid(col_coords, w_arr, indexing="ij")
        pix = (
            src_np[:, None, None, :]
            + sdd * np.sin(G)[None, :, :, None] * tangent[:, None, None, :]
            + sdd * np.cos(G)[None, :, :, None] * inward[:, None, None, :]
            + Wm[None, :, :, None] * vhat[:, None, None, :]
        )
        surface = KatNet.cylindrical_surface(sdd)
        alpha_m = du * u_cols / 2.0
    else:
        du = du_mm
        col_coords = (np.arange(u_cols) + 0.5 - u_cols / 2.0) * du
        Um, Wm = np.meshgrid(col_coords, w_arr, indexing="ij")
        pix = (
            src_np[:, None, None, :]
            + sdd * inward[:, None, None, :]
            + Um[None, :, :, None] * tangent[:, None, None, :]
            + Wm[None, :, :, None] * vhat[:, None, None, :]
        )
        surface = KatNet.flat_surface()
        alpha_m = float(np.arctan((u_cols * du / 2.0) / sdd))

    ray = pix - src_np[:, None, None, :]
    ray = ray / np.linalg.norm(ray, axis=-1, keepdims=True)
    center = np.array([3.0, -2.0, 1.0])
    oc = src_np[:, None, None, :] - center
    b = np.sum(oc * ray, axis=-1)
    c = np.sum(oc * oc, axis=-1) - 6.0 ** 2
    disc = np.maximum(b * b - c, 0.0)
    sino_uv = torch.from_numpy((2.0 * 0.0192 * np.sqrt(disc)).astype(np.float32))

    M = int(0.5 * v_rows * (1.0 + (np.pi / 2.0 + alpha_m) * np.tan(alpha_m)))
    psi_list = np.linspace(
        -np.pi / 2.0 - alpha_m, np.pi / 2.0 + alpha_m, 2 * M + 1
    ).astype(np.float32)
    geom = SimpleNamespace(
        detector_mode=mode,
        detector_cols=u_cols,
        detector_rows=v_rows,
        detector_rows_center=(v_rows + 1.0) / 2.0,
        detector_psize_u=np.float32(du),
        detector_psize_w=np.float32(dv_mm),
        col_coords=col_coords.astype(np.float32),
        row_coords=w_arr.astype(np.float32),
        cf1_col_coords=(col_coords + 0.5 * du).astype(np.float32),
        cf1_row_coords=(w_arr + (0.5 * dv_mm if mode == "flat" else 0.0)).astype(np.float32),
        psi_list=psi_list,
        sod=np.float32(sod),
        sdd=np.float32(sdd),
        pitch_per_turn_orig=np.float32(pitch),
        total_projs=n_views,
        delta_s=np.float32(delta_s),
        lambda_0=np.float32(angles[0]),
        source_pos=(np.arange(n_views) * delta_s).astype(np.float32),
        gantry_begin_z=np.float32(angles[0] * pitch / (2.0 * np.pi)),
        gantry_movements=(np.arange(n_views) * delta_s * pitch / (2.0 * np.pi)).astype(np.float32),
        x_coord=((np.arange(W) + 0.5 - W / 2.0) * dx).astype(np.float32),
        y_coord=((np.arange(H) + 0.5 - H / 2.0) * dy).astype(np.float32),
        z_coord=((np.arange(D) + 0.5 - D / 2.0) * dz).astype(np.float32),
        hu_factor=np.float32(0.0192),
        td_smoothing=np.float32(0.6),
        flip_x_direction=False,
    )
    return (
        geom,
        base_traj,
        angles,
        surface,
        sino_uv,
        (du_mm, dv_mm),
        (dz, dy, dx),
        pitch,
    )


@pytest.mark.parametrize("mode", ["curve", "flat"])
def test_bitwise_forward_autograd_parity_and_pipeline_consistency(mode: str):
    vol_shape = (6, 12, 16)
    (
        geom,
        base_traj,
        angles,
        surface,
        sino_base,
        det_spacing,
        vox_spacing,
        pitch,
    ) = _synthetic_sphere_scan(mode, vol_shape=vol_shape)

    gen = torch.Generator().manual_seed(12345)
    probe_weights = torch.randn(vol_shape, generator=gen, dtype=torch.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        shim_mod = importlib.import_module("katnet_diffct")
        shim_katsevich = shim_mod.katsevich

    def _eval_with_grads(recon_fn, *, wrap_deprecation: bool = False):
        sino = sino_base.clone().requires_grad_(True)
        win_alpha = torch.tensor(0.25, dtype=torch.float32, requires_grad=True)
        delta_z = torch.tensor(0.17, dtype=torch.float32, requires_grad=True)
        ez = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
        shifted_traj = (
            base_traj[0] + delta_z * ez,
            base_traj[1] + delta_z * ez,
            base_traj[2],
            base_traj[3],
        )

        def callable_window(length: int, device=None, dtype=None) -> torch.Tensor:
            freqs = torch.abs(torch.fft.fftfreq(length, device=device, dtype=dtype)) * 2.0
            return 1.0 - win_alpha.to(device=device, dtype=dtype) * freqs.square()

        if wrap_deprecation:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                vol = recon_fn(
                    sino,
                    shifted_traj,
                    vol_shape,
                    angles=angles,
                    detector_spacing=det_spacing,
                    voxel_spacing=vox_spacing,
                    detector_surface=surface,
                    detector=mode,
                    pitch=pitch,
                    window=callable_window,
                    z_chunk_size=2,
                    dtype=torch.float32,
                )
        else:
            vol = recon_fn(
                sino,
                shifted_traj,
                vol_shape,
                angles=angles,
                detector_spacing=det_spacing,
                voxel_spacing=vox_spacing,
                detector_surface=surface,
                detector=mode,
                pitch=pitch,
                window=callable_window,
                z_chunk_size=2,
                dtype=torch.float32,
            )

        loss = (vol * probe_weights).sum()
        loss.backward()
        assert sino.grad is not None and torch.isfinite(sino.grad).all()
        assert win_alpha.grad is not None and torch.isfinite(win_alpha.grad).all()
        assert delta_z.grad is not None and torch.isfinite(delta_z.grad).all()
        assert float(sino.grad.abs().max()) > 0.0
        assert abs(float(win_alpha.grad)) > 0.0
        assert abs(float(delta_z.grad)) > 0.0
        return (
            vol.detach(),
            sino.grad.detach(),
            win_alpha.grad.detach(),
            delta_z.grad.detach(),
        )

    vol_shim, sg_shim, wg_shim, zg_shim = _eval_with_grads(
        shim_katsevich, wrap_deprecation=True
    )
    vol_top, sg_top, wg_top, zg_top = _eval_with_grads(KatNet.katsevich)
    vol_func, sg_func, wg_func, zg_func = _eval_with_grads(KatNet.functional.katsevich)

    assert torch.equal(vol_shim, vol_top)
    assert torch.equal(vol_top, vol_func)
    assert torch.equal(sg_shim, sg_top)
    assert torch.equal(sg_top, sg_func)
    assert torch.equal(wg_shim, wg_top)
    assert torch.equal(wg_top, wg_func)
    assert torch.equal(zg_shim, zg_top)
    assert torch.equal(zg_top, zg_func)

    # Numerical consistency against KatNet.katsevich_reconstruct_pipeline
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        vol_sl_shim = shim_katsevich(
            sino_base,
            base_traj,
            vol_shape,
            angles=angles,
            detector_spacing=det_spacing,
            voxel_spacing=vox_spacing,
            detector_surface=surface,
            detector=mode,
            pitch=pitch,
            window="shepp-logan",
            z_chunk_size=2,
            dtype=torch.float32,
        )
    vol_sl_top = KatNet.katsevich(
        sino_base,
        base_traj,
        vol_shape,
        angles=angles,
        detector_spacing=det_spacing,
        voxel_spacing=vox_spacing,
        detector_surface=surface,
        detector=mode,
        pitch=pitch,
        window="shepp-logan",
        z_chunk_size=2,
        dtype=torch.float32,
    )
    vol_pipeline = KatNet.katsevich_reconstruct_pipeline(
        sino_base.transpose(1, 2).contiguous(),
        geom,
        device="cpu",
        dtype=torch.float32,
        hu_calibration=False,
        filter_name="shepp-logan",
        z_chunk_size=2,
        stream_filtering=True,
    )
    assert torch.equal(vol_sl_shim, vol_sl_top)
    assert torch.allclose(vol_sl_shim, vol_pipeline, rtol=1e-4, atol=1e-6)
