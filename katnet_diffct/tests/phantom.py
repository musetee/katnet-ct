"""Analytic phantom + exact cone-beam line integrals for the tests.

Analytic cylinder-and-spheres phantom with exact chord-length line integrals.
A water cylinder plus spheres of fixed HU; projections are exact chord
integrals computed on the physical detector of a
:class:`katnet_diffct.HelixGeometry`-compatible frame — no projector shared
with the implementation under test.
"""

from __future__ import annotations

import numpy as np

WATER_MU = 0.0192


def _chords(p_src, p_dst, center, axis, radii):
    """Analytic chord length through a spheroid along a batch of rays."""
    d = p_dst - p_src
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    e1 = np.cross(a, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-8:
        e1 = np.cross(a, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)

    def local(v):
        return np.stack([v @ e1, v @ e2, v @ a], axis=-1)

    q = local(d) / np.asarray(radii)
    c = local(p_src - center) / np.asarray(radii)
    A = (q * q).sum(-1)
    B = 2 * (q * c).sum(-1)
    C = (c * c).sum(-1) - 1.0   # |c + q t|^2 = 1 unit-spheroid equation
    disc = B * B - 4 * A * C
    length = np.zeros(A.shape)
    hit = disc > 0
    t0 = (-B[hit] - np.sqrt(disc[hit])) / (2 * A[hit])
    t1 = (-B[hit] + np.sqrt(disc[hit])) / (2 * A[hit])
    t0 = np.clip(t0, 0.0, 1.0)
    t1 = np.clip(t1, 0.0, 1.0)
    ray_len = np.linalg.norm(d[hit], axis=-1)
    length[hit] = np.clip(t1 - t0, 0.0, None) * ray_len
    return length


def analytic_projections(sources, pixel_points, shapes):
    """Exact line integrals from ``sources (views,3)`` to detector points
    ``pixel_points (views, ..., 3)`` (any per-view spatial shape).

    ``shapes`` is a list of ``(center, axis, radii, hu, kind)`` spheroids;
    ``kind="absolute"`` contributes ``mu`` over the chord, ``"delta"``
    contributes ``mu - mu_water`` (a feature embedded in the water body).
    """
    sources = np.asarray(sources, float)
    pix = np.asarray(pixel_points, float)
    out = np.zeros(pix.shape[:-1])
    for center, axis, radii, hu, kind in shapes:
        mu = WATER_MU * (1.0 + hu / 1000.0)
        gain = mu if kind == "absolute" else mu - WATER_MU
        out += gain * _chords(sources[:, None, None, :], pix,
                              np.asarray(center, float),
                              np.asarray(axis, float),
                              np.asarray(radii, float))
    return out


def water_cylinder(radius=100.0, half_length=40.0):
    return ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0),
            (radius, radius, half_length), 0.0, "absolute")


def sphere(cx, cy, cz, r, hu):
    return ((cx, cy, cz), (0.0, 0.0, 1.0), (r, r, r), float(hu), "delta")


def ground_truth(shape, spacing, center=(0.0, 0.0, 0.0), shapes=()):
    """Ground-truth attenuation volume (D, H, W), subsampled 3x per axis."""
    D, H, W = shape
    dz, dy, dx = spacing
    cx, cy, cz = center
    f = np.zeros((D * 3, H * 3, W * 3))
    zz = (np.arange(D * 3) + 0.5 - D * 1.5) * dz / 3 + cz
    yy = (np.arange(H * 3) + 0.5 - H * 1.5) * dy / 3 + cy
    xx = (np.arange(W * 3) + 0.5 - W * 1.5) * dx / 3 + cx
    Z, Y, X = np.meshgrid(zz, yy, xx, indexing="ij")
    P = np.stack([X, Y, Z], axis=-1)
    for center_s, axis, radii, hu, kind in shapes:
        rel = P - np.asarray(center_s, float)
        # quadratic form in the principal-axis frame (axes are z-aligned here)
        M = np.eye(3) / np.asarray(radii, float) ** 2
        inside = np.einsum("...i,ij,...j->...", rel, M, rel) <= 1.0
        mu = WATER_MU * (1.0 + hu / 1000.0)
        f[inside] += mu if kind == "absolute" else mu - WATER_MU
    return f.reshape(D, 3, H, 3, W, 3).mean(axis=(1, 3, 5))
