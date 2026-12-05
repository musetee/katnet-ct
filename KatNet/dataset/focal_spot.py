"""Source-only flying focal spot displacement in cylindrical coordinates."""

import torch


def shifted_source(radius, angle, z, dphi, dz, drho):
    return torch.stack(((radius + drho) * (angle + dphi).cos(),
                        (radius + drho) * (angle + dphi).sin(), z + dz), 1)
