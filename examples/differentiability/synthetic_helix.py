"""Synthetic helical projection and reconstruction helpers for CPU gradient tests."""
import math
from dataclasses import dataclass
import numpy as np
import torch

from katnet_diffct import cylindrical_surface, helical_trajectory, katsevich
F64 = torch.float64
SEED = 20261218

@dataclass(frozen=True)
class Fixture:
    sod: float = 570.0            # generic synthetic geometry (no real scanner card)
    sdd: float = 1040.0
    n_cols: int = 96              # U
    n_rows: int = 16              # V
    du_rad: float = 0.0012        # fan-angle pitch of the cylindrical detector
    dv_iso_mm: float = 1.5        # row pitch at isocentre
    views_per_turn: int = 128
    turns: int = 2
    pitch: float = 24.0           # mm per turn
    vol: tuple = (12, 20, 20)     # (D, H, W)
    spacing: tuple = (1.5, 1.5, 1.5)
    support_half: tuple = (2.5, 3.5, 3.5)   # cos^2 bump half-widths (voxels) of the u support
    blobs: tuple = (              # anisotropic Gaussian blobs: centre (x,y,z) mm, sigma mm, amplitude
        ((2.0, -3.0, 0.5), (5.0, 5.0, 6.0), 1.0),
        ((-4.0, 2.0, -1.5), (4.0, 4.0, 5.0), 0.6),
        ((1.0, 4.0, 2.0), (4.5, 4.5, 5.5), -0.4),
    )

    @property
    def du_mm(self):
        return self.du_rad * self.sdd

    @property
    def dv_mm(self):
        return self.dv_iso_mm * self.sdd / self.sod

    @property
    def n_views(self):
        return self.views_per_turn * self.turns


SMOKE = Fixture(n_cols=48, n_rows=12, views_per_turn=64, vol=(6, 10, 10), spacing=(2.0, 2.0, 2.0),
                support_half=(1.5, 2.5, 2.5), du_rad=0.0024, dv_iso_mm=2.0)

def view_angles(fx: Fixture) -> np.ndarray:
    step = 2 * np.pi / fx.views_per_turn
    return -np.pi * fx.turns + (np.arange(fx.n_views) + 0.5) * step


def build_trajectory(fx: Fixture, delta_z=0.0, *, xy_rotation=0.0):
    """Trajectory rebuilt from scratch; src_pos[:,2] and det_center[:,2] shifted by +delta_z.

    ``delta_z`` may be a 0-d tensor with requires_grad. ``xy_rotation`` rigidly rotates
    the source/detector xy about the z axis.
    """
    a = view_angles(fx) + float(xy_rotation)
    src, det, du, dv = helical_trajectory(a, fx.pitch * view_angles(fx) / (2 * np.pi),
                                          sod=fx.sod, sdd=fx.sdd, dtype=F64)
    if isinstance(delta_z, torch.Tensor) or float(delta_z) != 0.0:
        ez = torch.tensor([0.0, 0.0, 1.0], dtype=F64)
        src = src + torch.as_tensor(delta_z, dtype=F64) * ez
        det = det + torch.as_tensor(delta_z, dtype=F64) * ez
    return (src, det, du, dv)


def _erf(x):
    return torch.special.erf(torch.as_tensor(x, dtype=F64))


def analytic_sinogram(fx: Fixture) -> torch.Tensor:
    """Exact segment integrals of the Gaussian-blob phantom on the cylindrical detector.

    Data are generated once by the nominal scanner (delta_z = 0); no projector is shared
    with the implementation under test. Layout (views, U, V), float64.
    """
    src = build_trajectory(fx)[0].numpy()
    a = np.unwrap(np.arctan2(src[:, 1], src[:, 0]))
    tangent = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], 1)
    inward = np.stack([-np.cos(a), -np.sin(a), np.zeros_like(a)], 1)
    gamma = (np.arange(fx.n_cols) + 0.5 - fx.n_cols / 2) * fx.du_rad
    w = (np.arange(fx.n_rows) + 0.5 - fx.n_rows / 2) * fx.dv_mm
    G, Wm = np.meshgrid(gamma, w, indexing="ij")
    pix = (src[:, None, None, :] + fx.sdd * np.sin(G)[None, ..., None] * tangent[:, None, None, :]
           + fx.sdd * np.cos(G)[None, ..., None] * inward[:, None, None, :]
           + Wm[None, ..., None] * np.array([0.0, 0.0, 1.0]))
    s = torch.from_numpy(np.broadcast_to(src[:, None, None, :], pix.shape).copy())
    d = torch.from_numpy(pix) - s
    L = torch.linalg.vector_norm(d, dim=-1)
    q = d / L[..., None]
    out = torch.zeros(L.shape, dtype=F64)
    for c, sig, amp in fx.blobs:
        c, sig = torch.tensor(c, dtype=F64), torch.tensor(sig, dtype=F64)
        p_, q_ = (s - c) / sig, q / sig
        aa = (q_ * q_).sum(-1)
        bb = (p_ * q_).sum(-1)
        cc = (p_ * p_).sum(-1)
        r = torch.sqrt(2 * aa)
        out += amp * torch.exp(-0.5 * (cc - bb * bb / aa)) * torch.sqrt(math.pi / (2 * aa)) * (
            _erf((aa * L + bb) / r) - _erf(bb / r))
    return out


def recon(fx: Fixture, sino, *, dtype=F64, delta_z=0.0, iso_z=0.0, window="none", traj=None,
          angles=None, pitch=None, detector_spacing=None, voxel_spacing=None):
    """Public katsevich forward with everything rebuilt on each call."""
    traj = build_trajectory(fx, delta_z) if traj is None else traj
    iso = (torch.stack([torch.zeros((), dtype=F64), torch.zeros((), dtype=F64), iso_z])
           if isinstance(iso_z, torch.Tensor) else (0.0, 0.0, float(iso_z)))
    return katsevich(
        sino, traj, fx.vol, angles=angles,
        detector_spacing=(fx.du_mm, fx.dv_mm) if detector_spacing is None else detector_spacing,
        voxel_spacing=fx.spacing if voxel_spacing is None else voxel_spacing,
        isocenter=iso, detector_surface=cylindrical_surface(fx.sdd),
        pitch=fx.pitch if pitch is None else pitch, window=window,
        z_chunk_size=fx.vol[0], dtype=dtype)

def bump(fx: Fixture) -> torch.Tensor:
    D, H, W = fx.vol
    out = torch.ones(fx.vol, dtype=F64)
    for axis, (n, a) in enumerate(zip((D, H, W), fx.support_half)):
        i = torch.arange(n, dtype=F64) - (n - 1) / 2.0
        t = torch.where(i.abs() < a, torch.cos(0.5 * math.pi * i / a) ** 2, torch.zeros_like(i))
        shape = [1, 1, 1]
        shape[axis] = n
        out = out * t.view(shape)
    return out


def smooth_noise(fx: Fixture, gen, sigma=1.0) -> torch.Tensor:
    x = torch.randn(fx.vol, generator=gen, dtype=F64)
    r = 3
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=F64) / sigma) ** 2)
    k = k / k.sum()
    for axis in range(3):
        x = torch.movedim(x, axis, -1)
        shp = x.shape
        x = torch.nn.functional.conv1d(x.reshape(-1, 1, shp[-1]), k.view(1, 1, -1), padding=r)
        x = torch.movedim(x.reshape(shp), -1, axis)
    return x


def test_images(fx: Fixture) -> dict:
    """3 smooth random Gaussian fields + 1 smooth z-ramp, all supported inside the bump box."""
    B = bump(fx)
    g = torch.Generator().manual_seed(SEED)
    us = {}
    for k in range(3):
        u = smooth_noise(fx, g) * B
        us[f"gauss{k}"] = u / u.norm()
    zi = torch.arange(fx.vol[0], dtype=F64) - (fx.vol[0] - 1) / 2.0
    u = (zi / fx.support_half[0]).view(-1, 1, 1) * B
    us["zramp"] = u / u.norm()
    return us
