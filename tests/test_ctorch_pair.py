"""Contract checks plus an optional real CUDA test. No CTorch fixture required."""
import json
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

from KatNet.baseline import ctorch_pair, recon_cgls, recon_pwls_huber, recon_sirt
from KatNet.baseline.ctorch_pair import circular_parameters


def scan():
    return SimpleNamespace(
        source_pos=np.linspace(0, 3 * np.pi, 7), lambda_0=0.1,
        gantry_begin_z=5., gantry_movements=np.linspace(-7., 7., 7),
        sod=540., sdd=960., detector_rows=13, detector_cols=33,
        row_coords=np.arange(-6., 7.) + .3, col_coords=(np.arange(-16., 17.) + .25) / 960.,
        detector_mode="curve", ffs_reverse_views=True)


@pytest.mark.parametrize("module", [recon_sirt, recon_cgls, recon_pwls_huber])
def test_cli_default_and_opt_in(module):
    parser = module.build_parser()
    args = ["--proj-folder", "test"]
    assert parser.parse_args(args).projector == "diffct"
    for backend in ("diffct", "ctorch"):
        assert parser.parse_args(args + ["--backend", backend]).projector == backend
    with pytest.raises(SystemExit):
        parser.parse_args(args + ["--backend", "torch"])


def test_reversed_focal_motion_and_signed_axes():
    g = scan()
    g.row_coords = g.row_coords[::-1]
    p = SimpleNamespace(dangles=np.linspace(-.001, .001, 7), dz=np.arange(7.) * .1,
                        drho=np.linspace(-.04, .04, 7))
    vg = recon_sirt.build_vector_geometry(g, p, volume_center=(3., -2., 4.))
    a, flips = circular_parameters(vg)
    assert flips == (-1, -2)
    assert all(v.shape == (7,) for v in a.values())
    np.testing.assert_allclose(a["zOfst"], -1. - g.gantry_movements)
    np.testing.assert_allclose(a["zSrc"], -p.dz[::-1], atol=1e-12)
    np.testing.assert_allclose(a["uOfst"], -.25)
    np.testing.assert_allclose(a["vOfst"], .3)
    np.testing.assert_allclose(a["SAD"], (540 + p.drho[::-1]) * np.cos(p.dangles[::-1]))
    np.testing.assert_allclose(a["xSrc"], -(540 + p.drho[::-1]) * np.sin(p.dangles[::-1]), atol=1e-12)
    np.testing.assert_allclose(a["SDD"] - a["SAD"], 420.)
    np.testing.assert_allclose(np.sin(a["viewAngles"]), np.cos(g.source_pos + .1))


def test_absent_dependency_and_no_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "CTorch", None)
    args = scan(), None, (9, 9, 9), 1., np.zeros(3)
    with pytest.raises(ImportError, match="authorized CTorch"):
        recon_sirt.build_projector(*args, "cuda:0", projector="ctorch")
    with pytest.raises(ValueError, match="requires CUDA"):
        recon_sirt.build_projector(*args, "cpu", projector="ctorch")
    with pytest.raises(ValueError, match="Unknown projector"):
        recon_sirt.build_projector(*args, "cpu", projector="other")


def test_diffct_selection_preserves_kernel(monkeypatch):
    pytest.importorskip("diffct")
    monkeypatch.setitem(sys.modules, "CTorch", None)
    args = scan(), None, (9, 9, 9), 1., np.zeros(3), "cpu"
    a, b = [recon_sirt.build_projector(*args, backend="torch", **kw)
            for kw in ({}, {"projector": "diffct"})]
    assert a.backend == b.backend == "torch"
    x = torch.ones(a.volume_shape)
    f = a.project(x)
    assert f.max() > 0
    torch.testing.assert_close(f, b.project(x), rtol=0, atol=0)
    torch.testing.assert_close(a.backproject(f), b.backproject(f), rtol=0, atol=0)


def test_wrong_version_and_invalid_options(monkeypatch):
    monkeypatch.setitem(sys.modules, "CTorch", SimpleNamespace(__version__="1.0"))
    args = scan(), None, (9, 9, 9), 1., np.zeros(3), "cuda:0"
    with pytest.raises(RuntimeError, match="version 2.0.0"):
        recon_sirt.build_projector(*args, projector="ctorch")
    for options in (dict(backend="auto"), dict(distributed=True), dict(view_chunk_size=0)):
        with pytest.raises(ValueError):
            recon_sirt.build_projector(*args, projector="ctorch", **options)
    for shape, size in (((1, 0, 3), 1.), ((1, 2), 1.), ((3, 3, 3), np.inf)):
        with pytest.raises(ValueError):
            ctorch_pair.CTorchPair(recon_sirt.build_vector_geometry(scan()), shape, size, "cuda")


@pytest.mark.parametrize("module,command,extra", [
    (recon_sirt, recon_sirt.sirt_recon, []),
    (recon_sirt, recon_sirt.sirt_recon, ["--algorithm", "cgls"]),
    (recon_cgls, lambda args: recon_cgls.cgls_recon(args, 0.), []),
    (recon_pwls_huber, recon_pwls_huber.pwls_huber_recon, []),
])
def test_command_rejects_distributed_or_missing_ctorch(monkeypatch, module, command, extra):
    args = module.build_parser().parse_args(["--proj-folder", "unused", "--backend", "ctorch", *extra])
    monkeypatch.setitem(sys.modules, "CTorch", None)
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="single GPU"):
        command(args)
    monkeypatch.delenv("WORLD_SIZE")
    with pytest.raises(ImportError, match="authorized CTorch"):
        command(args)


@pytest.mark.parametrize("saved,requested", [(None, "ctorch"), ("diffct", "ctorch"), ("ctorch", "diffct")])
def test_resume_checks_backend_before_loading_volume(tmp_path, saved, requested):
    record = dict(iterations=1, relative_residual=[], relative_update=[], seconds=[], normal_residual=[])
    if saved:
        record["backend"] = saved
    (tmp_path / recon_cgls.STATE_FILE).write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="different projector"):
        recon_cgls._restore_checkpoint(tmp_path, torch.zeros(1), 0, requested)
    if saved:
        np.save(tmp_path / recon_cgls.STATE_VOLUME, np.ones(1, np.float32))
        assert recon_cgls._restore_checkpoint(tmp_path, torch.zeros(1), 0, saved) == record


def test_reject_malformed_scan_and_measurements():
    g = scan()
    g.row_coords[0] += .2
    with pytest.raises(ValueError, match="uniform"):
        ctorch_pair.validate_scan(g)
    g = scan()
    g.source_pos[2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ctorch_pair.validate_scan(g)
    for rays in (np.zeros((7, 33, 13)), np.full((7, 13, 33), np.nan)):
        with pytest.raises(ValueError, match="sinogram"):
            ctorch_pair.validate_measurements(rays, scan())


def test_reject_incompatible_geometry():
    g = scan()
    g.detector_mode = "flat"
    with pytest.raises(ValueError, match="curved detector"):
        circular_parameters(recon_sirt.build_vector_geometry(g))
    g = scan()
    g.col_coords *= 30
    p = SimpleNamespace(drho=np.full(7, 10.))
    with pytest.raises(ValueError, match="Radial focal shift"):
        circular_parameters(recon_sirt.build_vector_geometry(g, p))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a locked CUDA device")
def test_native_chunking_and_adjoint():
    pytest.importorskip("CTorch")
    args = scan(), None, (19, 17, 15), 1., np.array([0., 0., 5.]), "cuda:0"
    op, split = [recon_sirt.build_projector(*args, projector="ctorch", view_chunk_size=n)
                 for n in (7, 3)]
    torch.manual_seed(12)
    x = torch.rand(op.volume_shape, device="cuda:0")
    y = torch.rand(op.projection_shape, device="cuda:0")
    f, b = op.project(x), op.backproject(y)
    assert torch.isfinite(f).all() and torch.isfinite(b).all() and f.max() > 0 and b.max() > 0
    for func, bad in ((op.project, x[1:]), (op.backproject, y.double()), (op.project, x * torch.nan)):
        with pytest.raises(ValueError):
            func(bad)
    torch.testing.assert_close(f, split.project(x), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(b, split.backproject(y), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close((f.double() * y).sum(), (x.double() * b).sum(), atol=1e-5, rtol=1e-4)
