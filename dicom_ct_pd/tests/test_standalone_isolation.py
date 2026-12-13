"""Standalone isolation, zero-PYTHONPATH shim, and packaging tests for dicom_ct_pd."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PACKAGE_ROOT / "src"
PKG_DIR = SRC_DIR / "dicom_ct_pd"
REPO_ROOT = PACKAGE_ROOT.parent

FORBIDDEN_IMPORTS = frozenset({
    "torch",
    "KatNet",
    "katnet_diffct",
    "diffct",
    "scipy",
    "pandas",
    "yaml",
    "matplotlib",
})

EXPECTED_CALIBRATION_CSVS = (
    "default_dicom_ct_pd.csv",
    "ge_discovery_ct750_mayo.csv",
    "ge_discovery_ct750_mayo_legacy_manual_calib.csv",
    "siemens_definition_flash_mayo.csv",
    "siemens_definition_flash_mayo_legacy_manual_calib.csv",
)


def _iter_imported_roots(tree: ast.AST) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name.split(".", 1)[0]))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module.split(".", 1)[0]))
    return found


def test_ast_forbids_heavy_or_parent_imports():
    py_files = sorted(PKG_DIR.rglob("*.py"))
    assert py_files, f"No Python modules found under {PKG_DIR}"
    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno, root in _iter_imported_roots(tree):
            if root in FORBIDDEN_IMPORTS:
                violations.append(f"{path.relative_to(PACKAGE_ROOT)}:{lineno} imports {root!r}")
    assert not violations, "Forbidden imports in standalone dicom_ct_pd:\n" + "\n".join(violations)


def test_subprocess_runs_with_torch_katnet_and_tqdm_blocked(tmp_path):
    script = f"""
import importlib.abc
import math
import struct
import sys
from pathlib import Path

BLOCKED = {{"torch", "KatNet", "katnet_diffct", "diffct", "tqdm"}}

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".", 1)[0]
        if root in BLOCKED:
            raise ImportError(f"Blocked optional/forbidden dependency: {{fullname}}")
        return None

sys.meta_path.insert(0, Blocker())

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

import dicom_ct_pd
from dicom_ct_pd import (
    build_geometry_dict,
    build_vector_geometry,
    read_dicom,
    read_dicom_img_geometry,
    resampling_indices_np,
    select_scanner_card,
    solver_grid,
    sub_helix_geometry,
)

# Confirm blocked modules truly fail if imported
for name in ("torch", "KatNet", "tqdm"):
    try:
        __import__(name)
    except ImportError:
        pass
    else:
        raise AssertionError(f"{{name}} should have been blocked")

proj_dir = Path({str(tmp_path / "proj")!r})
img_dir = Path({str(tmp_path / "img")!r})
proj_dir.mkdir()
img_dir.mkdir()

rotview, n_views, nu, nv = 16, 32, 16, 8
for k in range(n_views):
    p = proj_dir / f"proj_{{k:04d}}.dcm"
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(str(p), {{}}, file_meta=meta, preamble=bytes(128))
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Manufacturer = "SIEMENS"
    ds.Rows, ds.Columns = nu, nv
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
    ds.PixelRepresentation = 0
    ds.RescaleSlope, ds.RescaleIntercept = 0.001, 0.0
    ds.add_new(0x7029100B, "OB", b"CYLINDRICAL")
    ds.add_new(0x70291002, "UN", struct.pack("<f", 1.2858))
    ds.add_new(0x70291006, "UN", struct.pack("<f", 1.0947))
    ds.add_new(0x70311033, "UN", struct.pack("<2f", 8.5, 4.5))
    ds.add_new(0x70331013, "UN", int(rotview).to_bytes(2, "little", signed=False))
    ds.add_new(0x70311001, "UN", struct.pack("<f", float((-k * 2.0 * math.pi / rotview) % (2.0 * math.pi))))
    ds.add_new(0x70311002, "UN", struct.pack("<f", float(100.0 + k * (32.0 / rotview))))
    ds.add_new(0x70311003, "UN", struct.pack("<f", 595.0))
    ds.add_new(0x70311031, "UN", struct.pack("<f", 1085.6))
    ds.add_new(0x7033100E, "OB", b"FFSZ")
    ds.add_new(0x7033100B, "UN", struct.pack("<f", 0.0))
    ds.add_new(0x7033100C, "UN", struct.pack("<f", -0.66 if k % 2 else 0.0))
    ds.add_new(0x7033100D, "UN", struct.pack("<f", 5.45 if k % 2 else 0.0))
    ds.add_new(0x70411001, "FL", 0.0192)
    ds.PixelData = np.full((nv, nu), 1000, dtype="<u2").tobytes()
    pydicom.dcmwrite(str(p), ds)

for s in range(4):
    p = img_dir / f"img_{{s:03d}}.dcm"
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(str(p), {{}}, file_meta=meta, preamble=bytes(128))
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Manufacturer = "SIEMENS"
    ds.ManufacturerModelName = "Somatom Definition Flash"
    ds.PatientPosition = "FFS"
    ds.Rows, ds.Columns = 8, 8
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
    ds.PixelRepresentation = 1
    ds.ImagePositionPatient = [-50.0, -50.0, float(-100.0 - 1.5 * s)]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.PixelSpacing = [1.0, 1.0]
    ds.SliceThickness = 1.5
    ds.SmallestImagePixelValue = -1024
    ds.LargestImagePixelValue = 3071
    ds.WindowCenter, ds.WindowWidth = 40.0, 400.0
    ds.TableHeight = 0.0
    ds.RescaleSlope, ds.RescaleIntercept = 1.0, -1024.0
    ds.PixelData = np.zeros(64, dtype="<i2").tobytes()
    pydicom.dcmwrite(str(p), ds)

sino, proj_parser = read_dicom(0, n_views, str(proj_dir), verbose=False)
img_parser = read_dicom_img_geometry(0, 4, str(img_dir))
geom = build_geometry_dict(proj_parser, img_parser, if_reverse_projection_order=True)
grid = solver_grid(geom, padded=True)
vg = build_vector_geometry(geom, proj_parser, volume_center=grid.center, apply_ffs=True)
src, det, u, v = vg.to_diffct_arrays()
assert sino.shape == (n_views, nv, nu)
assert src.shape == (n_views, 3) and vg.ffs_applied is True
col_i, row_i = resampling_indices_np(geom, (0.0, -0.66, 5.45))
assert col_i.shape == (nv, nu) and row_i.shape == (nv, nu)
sub = sub_helix_geometry(geom, np.arange(1, n_views, 2), (0.0, -0.66, 5.45))
assert abs(float(sub.sod) - (595.0 + 5.45)) < 1e-4
assert select_scanner_card("SIEMENS").load_calibration().z_index_offset == -0.30
assert "torch" not in sys.modules and "KatNet" not in sys.modules and "tqdm" not in sys.modules
print("STANDALONE_ISOLATION_OK", dicom_ct_pd.__version__)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    proc = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(SRC_DIR)!r})\n" + script],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "STANDALONE_ISOLATION_OK 0.1.0" in proc.stdout


def test_katnet_dataset_imports_from_repo_root_without_pythonpath():
    if not (REPO_ROOT / "KatNet" / "dataset").is_dir():
        pytest.skip("Only runs inside the full katnet-ct checkout")
    script = """
import sys
import KatNet.dataset as kd
import KatNet.dataset.geometry as kg
import KatNet.dataset.scanner_cards as ksc
import KatNet.dataset.scanner_cards.registry as kreg
import dicom_ct_pd
import dicom_ct_pd.scanner_cards.registry as dreg

assert kg.build_geometry_dict is dicom_ct_pd.build_geometry_dict
assert kreg.SCANNER_CARDS is dreg.SCANNER_CARDS
assert ksc.select_scanner_card is dicom_ct_pd.select_scanner_card
assert ksc.select_scanner_card("GE").load_calibration().z_index_offset == -0.77
assert ksc.select_scanner_card("SIEMENS").load_calibration().z_index_offset == -0.30
assert not (kd.__file__ is None)
print("ZERO_PYTHONPATH_SHIM_OK")
"""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_PYTHONPATH_SHIM_OK" in proc.stdout

    # Also verify python -m KatNet.dataset.scanner_cards works without PYTHONPATH
    cli_proc = subprocess.run(
        [sys.executable, "-m", "KatNet.dataset.scanner_cards"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_proc.returncode == 0, f"STDOUT:\n{cli_proc.stdout}\nSTDERR:\n{cli_proc.stderr}"
    assert "ge_discovery_ct750_mayo" in cli_proc.stdout
    assert "siemens_definition_flash_mayo" in cli_proc.stdout
    assert "default_dicom_ct_pd" in cli_proc.stdout


def test_wheel_build_ships_all_calibration_csvs_and_loads_outside_repo(tmp_path):
    # Copy package metadata & sources to tmp_path so setuptools never dirties the repo tree
    pkg_copy = tmp_path / "pkg"
    pkg_copy.mkdir()
    shutil.copy2(PACKAGE_ROOT / "pyproject.toml", pkg_copy / "pyproject.toml")
    shutil.copy2(PACKAGE_ROOT / "README.md", pkg_copy / "README.md")
    shutil.copytree(
        SRC_DIR,
        pkg_copy / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
    )

    wheel_dir = tmp_path / "dist"
    wheel_dir.mkdir()
    build_script = f"""
import os
from setuptools import build_meta
os.chdir({str(pkg_copy)!r})
whl_name = build_meta.build_wheel({str(wheel_dir)!r})
print("BUILT_WHEEL", whl_name)
"""
    build = subprocess.run(
        [sys.executable, "-c", build_script],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert build.returncode == 0, f"wheel build failed:\nSTDOUT:\n{build.stdout}\nSTDERR:\n{build.stderr}"
    wheels = list(wheel_dir.glob("dicom_ct_pd-*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel in {wheel_dir}, found {wheels}"

    target_dir = tmp_path / "site"
    with zipfile.ZipFile(wheels[0]) as zf:
        names = set(zf.namelist())
        for csv_name in EXPECTED_CALIBRATION_CSVS:
            assert f"dicom_ct_pd/scanner_cards/calibration/{csv_name}" in names
        zf.extractall(target_dir)

    cal_dir = target_dir / "dicom_ct_pd" / "scanner_cards" / "calibration"
    installed_csvs = sorted(p.name for p in cal_dir.glob("*.csv"))
    assert installed_csvs == sorted(EXPECTED_CALIBRATION_CSVS)

    # Verify the installed wheel copy loads calibration CSVs from target_dir without repo access or torch/KatNet
    verify_script = f"""
import importlib.abc
import sys
from pathlib import Path

target = Path({str(target_dir)!r}).resolve()
sys.path.insert(0, str(target))

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] in {{"torch", "KatNet", "tqdm"}}:
            raise ImportError(fullname)
        return None

sys.meta_path.insert(0, Blocker())

import dicom_ct_pd
pkg_path = Path(dicom_ct_pd.__file__).resolve()
assert pkg_path.is_relative_to(target), f"Loaded from {{pkg_path}} instead of {{target}}"
ge = dicom_ct_pd.select_scanner_card("GE").load_calibration()
si = dicom_ct_pd.select_scanner_card("SIEMENS").load_calibration()
df = dicom_ct_pd.select_scanner_card("UNKNOWN").load_calibration()
assert Path(ge.source).resolve().is_relative_to(target)
assert (ge.detector_col_offset, ge.z_index_offset) == (-1.5, -0.77)
assert (si.detector_col_offset, si.z_index_offset) == (0.0, -0.30)
assert (df.x_index_offset, df.y_index_offset, df.z_index_offset) == (0.0, 0.0, 0.0)
print("INSTALLED_WHEEL_OK")
"""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", verify_script],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "INSTALLED_WHEEL_OK" in proc.stdout
