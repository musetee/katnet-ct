"""Optional, single-device CTorch 2.0 curved ray pair for KatNet solvers."""
from __future__ import annotations

import math
from numbers import Integral

import numpy as np
import torch


def require_ctorch(device):
    """Check the separately installed runtime before scan processing."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("The CTorch ray pair requires CUDA")
    try:
        import CTorch
    except ImportError as exc:
        raise ImportError("Install the authorized CTorch 2.0.0 CUDA wheel separately") from exc
    if getattr(CTorch, "__version__", None) != "2.0.0":
        raise RuntimeError("The CTorch adapter requires version 2.0.0")
    from CTorch.utils.geometry import CircGeom3D
    from CTorch.projector.projector_interface import Projector

    if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
        raise ValueError(f"CTorch requires an available CUDA device, got {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device, CircGeom3D, Projector


def validate_scan(geometry):
    """Check inputs before conversion to a constant-pitch detector."""
    if getattr(geometry, "detector_mode", None) != "curve":
        raise ValueError("CTorch requires a calibrated curved detector")
    if not (0 < geometry.sod < geometry.sdd < math.inf):
        raise ValueError("Expected finite distances with 0 < SOD < SDD")
    for name in ("source_pos", "gantry_movements", "row_coords", "col_coords"):
        values = np.asarray(getattr(geometry, name), dtype=float)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError(f"{name} must be a nonempty finite vector")
        if name.endswith("_coords") and values.size > 1:
            steps = np.diff(values)
            if not np.allclose(steps, np.median(steps), rtol=1e-3, atol=0):
                raise ValueError(f"CTorch requires uniform {name}")


def validate_measurements(sinogram, geometry, weights=None):
    shape = (len(geometry.source_pos), geometry.detector_rows, geometry.detector_cols)
    for name, array in (("sinogram", sinogram), ("weights", weights)):
        if name == "weights" and array is None:
            continue
        if np.shape(array) != shape or not np.isfinite(array).all():
            raise ValueError(f"Expected finite {name} with shape {shape}")


def circular_parameters(vg):
    """Express a KatNet cylinder in CTorch's rotating frame, in mm and radians."""
    if vg.detector_mode != "curve":
        raise ValueError("CTorch requires a calibrated curved detector")
    phi = np.asarray(vg.source_angles)
    n = phi.size
    if not n or phi.shape != (n,) or np.shape(vg.source_z) != (n,) or np.shape(vg.source) != (n, 3):
        raise ValueError("Expected one angle, height and source point per view")
    if not all(np.isfinite(a).all() for a in (phi, vg.source, vg.source_z, vg.detector, vg.volume_center,
                                              vg.detector_spacing, vg.detector_offset_uv, vg.sod, vg.sdd)):
        raise ValueError("CTorch geometry must be finite")
    if not 0 < vg.sod < vg.sdd or min(vg.detector_spacing) <= 0:
        raise ValueError("Invalid source distances or detector spacing")
    cx, cy, cz = vg.volume_center
    co, si = np.cos(phi), np.sin(phi)
    x, y, z = (vg.source + vg.volume_center).T
    # Source at +Y at zero, increasing angle rotates towards +X.
    # Tangential and axial focal shifts affect only the source.
    sad = x * co + y * si
    radial = sad - vg.sod
    du, dv = vg.detector_spacing
    u0, v0 = vg.detector_offset_uv
    # Recentring the cylinder at a radially shifted source preserves its
    # midpoint and arc pitch but changes curvature. Reject appreciable shifts.
    edge_angle = (abs(u0) + du * vg.detector_shape[0] / 2) / vg.sdd
    if edge_angle >= math.pi / 2 or np.any(sad <= 0):
        raise ValueError("CTorch requires a forward-facing detector and positive source radii")
    if np.max(np.abs(radial)) * edge_angle ** 2 / 2 > 0.02 * du:
        raise ValueError("Radial focal shift exceeds the CTorch curved-panel tolerance")
    theta = u0 / vg.sdd
    tangent = np.column_stack((-np.sin(phi - theta), np.cos(phi - theta), np.zeros(n)))
    u_sign = 1 if np.dot(vg.u_axis[0], tangent[0]) > 0 else -1
    v_sign = 1 if vg.v_axis[0, 2] > 0 else -1
    if not (np.allclose(vg.u_axis, u_sign * tangent, atol=1e-6)
            and np.allclose(vg.v_axis, [0, 0, v_sign], atol=1e-6)):
        raise ValueError("Detector axes are inconsistent with circular geometry")
    flips = tuple(d for d, flip in [(-1, u_sign > 0), (-2, v_sign < 0)] if flip)
    arrays = dict(viewAngles=np.remainder(math.pi / 2 - phi, 2 * math.pi),
                  SAD=sad, SDD=vg.sdd + radial,
                  xOfst=np.full(n, cx), yOfst=np.full(n, cy), zOfst=cz - vg.source_z,
                  xSrc=x * si - y * co, zSrc=z - vg.source_z,
                  uOfst=np.full(n, -u0), vOfst=np.full(n, v0))
    if any(a.shape != (n,) or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Invalid CTorch per-view parameters")
    return arrays, flips


class CTorchPair:
    """Map (z,y,x) to (view,u,v) and back. No alternate projection mode."""
    dtype = torch.float32
    backend = "ctorch"

    def __init__(self, vg, volume_shape, voxel_size, device, *, view_chunk_size=512):
        if len(volume_shape) != 3 or any(not isinstance(d, Integral) or isinstance(d, bool) or d <= 0
                                         for d in (*volume_shape, *vg.detector_shape)):
            raise ValueError("Expected positive integer volume and detector dimensions")
        if not np.isscalar(voxel_size) or not 0 < voxel_size < math.inf:
            raise ValueError("Expected a positive finite cubic voxel size")
        if type(view_chunk_size) is not int or view_chunk_size <= 0:
            raise ValueError("view_chunk_size must be a positive integer")
        arrays, self.flips = circular_parameters(vg)
        self.device, CircGeom3D, Projector = require_ctorch(device)
        nz, ny, nx = self.volume_shape = tuple(volume_shape)
        nu, nv = self.detector_shape = vg.detector_shape
        n = len(vg.source_angles)
        self.projection_shape = (n, nu, nv)
        self.blocks = []
        du, dv = vg.detector_spacing
        for start in range(0, n, view_chunk_size):
            sl = slice(start, min(start + view_chunk_size, n))
            batch = {key: torch.from_numpy(np.ascontiguousarray(a[sl], dtype=np.float32))
                     for key, a in arrays.items()}
            geom = CircGeom3D(nx=nx, ny=ny, nz=nz, dx=voxel_size, dy=voxel_size, dz=voxel_size,
                              nu=nu, nv=nv, nView=sl.stop-sl.start, du=du, dv=dv,
                              detType="curve", fixed=False, **batch)
            if any(not torch.equal(getattr(geom, k), v) for k, v in batch.items()):
                raise ValueError("CTorch changed per-view geometry")
            self.blocks.append((sl, Projector(geom, "proj", "ray", "forward", subset=1),
                                Projector(geom, "proj", "ray", "back", subset=1)))

    def _check(self, tensor, shape):
        if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape
                or tensor.dtype != self.dtype or tensor.device != self.device):
            raise ValueError(f"Expected float32 {shape} on {self.device}")
        if not torch.isfinite(tensor).all():
            raise ValueError("CTorch inputs must be finite")

    def project(self, volume):
        self._check(volume, self.volume_shape)
        image = volume.contiguous()[None, None]
        out = volume.new_empty(self.projection_shape)
        with torch.cuda.device(self.device):
            for sl, forward, _ in self.blocks:
                part = forward(image)[0, 0]
                out[sl].copy_((part.flip(self.flips) if self.flips else part).transpose(1, 2))
        return out

    def backproject(self, rays):
        self._check(rays, self.projection_shape)
        out = rays.new_zeros(self.volume_shape)
        with torch.cuda.device(self.device):
            for sl, _, back in self.blocks:
                part = rays[sl].transpose(1, 2)
                if self.flips:
                    part = part.flip(self.flips)
                out.add_(back(part.contiguous()[None, None])[0, 0])
        return out
