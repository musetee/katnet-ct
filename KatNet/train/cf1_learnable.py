"""Learnable CF1 derivative filters.

This module keeps the baseline CF1 finite-difference stencil as a fixed
initialization and learns a residual correction over a configurable odd 3D
receptive field spanning source angle, detector row, and detector column.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableCF1Derivative(nn.Module):
    """Analytical CF1 derivative plus a trainable 3D residual convolution."""

    PARAMETERIZATION = "geometry_scaled_dimensionless_v1"
    ABSOLUTE_PARAMETERIZATION = "absolute_residual_v1"

    def __init__(
        self,
        kernel_size_lambda: int = 3,
        kernel_size_w: int = 1,
        kernel_size_alpha: int = 3,
        eps: float = 1e-8,
        residual_init_std: float = 0.0,
        residual_parameterization: str = PARAMETERIZATION,
    ):
        super().__init__()
        if kernel_size_lambda < 3 or kernel_size_alpha < 3:
            raise ValueError("kernel_size_lambda and kernel_size_alpha must be >= 3")
        if kernel_size_lambda % 2 == 0 or kernel_size_alpha % 2 == 0:
            raise ValueError("kernel_size_lambda and kernel_size_alpha must be odd")
        if kernel_size_w < 1 or kernel_size_w % 2 == 0:
            raise ValueError("kernel_size_w must be a positive odd integer")

        self.kernel_size_lambda = int(kernel_size_lambda)
        self.kernel_size_w = int(kernel_size_w)
        self.kernel_size_alpha = int(kernel_size_alpha)
        self.pad_lambda = self.kernel_size_lambda // 2
        self.pad_w = self.kernel_size_w // 2
        self.pad_alpha = self.kernel_size_alpha // 2
        self.eps = float(eps)
        if residual_parameterization not in {
            self.PARAMETERIZATION,
            self.ABSOLUTE_PARAMETERIZATION,
        }:
            raise ValueError(
                f"Unknown CF1 residual parameterization: {residual_parameterization}"
            )
        self.parameterization = residual_parameterization

        self.residual_kernel = nn.Parameter(
            torch.zeros(
                (
                    1,
                    1,
                    self.kernel_size_lambda,
                    self.kernel_size_w,
                    self.kernel_size_alpha,
                ),
                dtype=torch.float32,
            )
        )
        if residual_init_std != 0 and self.parameterization == self.PARAMETERIZATION:
            raise ValueError("Dimensionless CF1 residuals require residual_init_std=0")
        if residual_init_std > 0:
            nn.init.normal_(
                self.residual_kernel, mean=0.0, std=float(residual_init_std)
            )
        self.last_geometry_spacings = None

        self.register_buffer("lambda_template", self._build_template("lambda"), persistent=False)
        self.register_buffer("alpha_template", self._build_template("alpha"), persistent=False)

    def _build_template(self, template_name: str) -> torch.Tensor:
        template = torch.zeros(
            (
                1,
                1,
                self.kernel_size_lambda,
                self.kernel_size_w,
                self.kernel_size_alpha,
            ),
            dtype=torch.float32,
        )
        lambda_start = self.kernel_size_lambda // 2
        w_center = self.kernel_size_w // 2
        alpha_start = self.kernel_size_alpha // 2

        if template_name == "lambda":
            stencil = np.array([[-1.0, -1.0], [1.0, 1.0]], dtype=np.float32)
        elif template_name == "alpha":
            stencil = np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=np.float32)
        else:
            raise ValueError(f"Unknown template_name: {template_name}")

        template[0, 0, lambda_start, w_center, alpha_start] = float(stencil[0, 0])
        template[0, 0, lambda_start, w_center, alpha_start + 1] = float(stencil[0, 1])
        template[0, 0, lambda_start + 1, w_center, alpha_start] = float(stencil[1, 0])
        template[0, 0, lambda_start + 1, w_center, alpha_start + 1] = float(stencil[1, 1])
        return template

    def get_extra_state(self):
        return {"parameterization": self.parameterization}

    def set_extra_state(self, state):
        saved = state.get("parameterization") if isinstance(state, dict) else None
        if saved != self.parameterization:
            raise ValueError(
                "Incompatible CF1 checkpoint parameterization: checkpoint="
                f"{saved or 'unmarked absolute residual'}, "
                f"model={self.parameterization}. Start fresh training, or use "
                "the explicit absolute-residual mode."
            )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        extra_state_key = prefix + "_extra_state"
        if (
            extra_state_key not in state_dict
            and self.parameterization == self.ABSOLUTE_PARAMETERIZATION
        ):
            # Unmarked absolute-residual checkpoints predate extra-state
            # metadata. This parameterization is
            # only selected explicitly by the configuration loader.
            state_dict[extra_state_key] = {
                "parameterization": self.ABSOLUTE_PARAMETERIZATION
            }
        self.set_extra_state(state_dict.get(extra_state_key))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def residual_scale(self, geometry=None, *, delta_s=None, detector_psize_u=None):
        """Positive scalar applied to every coefficient of the dimensionless residual."""
        if geometry is not None:
            delta_s, detector_psize_u = geometry.delta_s, geometry.detector_psize_u
        if delta_s is None or detector_psize_u is None:
            raise ValueError("CF1 scale requires geometry or both spacings")
        spacings = (float(delta_s), float(detector_psize_u))
        if any(not np.isfinite(value) or value == 0 for value in spacings):
            raise ValueError("CF1 spacings must be finite and nonzero")
        return 0.5 * (1.0 / abs(spacings[0]) + 1.0 / abs(spacings[1]))

    def applied_residual_scale(
        self, geometry=None, *, delta_s=None, detector_psize_u=None
    ):
        """Return the multiplier used for this model's stored residual."""
        if self.parameterization == self.ABSOLUTE_PARAMETERIZATION:
            return 1.0
        return self.residual_scale(
            geometry,
            delta_s=delta_s,
            detector_psize_u=detector_psize_u,
        )

    def baseline_kernel(
        self,
        geometry: Any | None = None,
        *,
        delta_s: float | None = None,
        detector_psize_u: float | None = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if geometry is not None:
            delta_s = float(geometry.delta_s)
            detector_psize_u = float(geometry.detector_psize_u)
        if delta_s is None or detector_psize_u is None:
            raise ValueError(
                "effective_kernel requires geometry or both delta_s and "
                "detector_psize_u"
            )
        self.residual_scale(delta_s=delta_s, detector_psize_u=detector_psize_u)
        self.last_geometry_spacings = (float(delta_s), float(detector_psize_u))
        device = device if device is not None else self.residual_kernel.device
        delta_s = torch.as_tensor(float(delta_s), device=device, dtype=dtype)
        detector_psize_u = torch.as_tensor(
            float(detector_psize_u), device=device, dtype=dtype
        )
        baseline_kernel = 0.5 * (
            self.lambda_template.to(device=device, dtype=dtype) / delta_s
            + self.alpha_template.to(device=device, dtype=dtype) / detector_psize_u
        )
        return baseline_kernel

    def effective_kernel(
        self,
        geometry=None,
        *,
        delta_s=None,
        detector_psize_u=None,
        device=None,
        dtype=torch.float32,
    ):
        baseline = self.baseline_kernel(
            geometry,
            delta_s=delta_s,
            detector_psize_u=detector_psize_u,
            device=device,
            dtype=dtype,
        )
        scale = self.applied_residual_scale(
            geometry,
            delta_s=delta_s,
            detector_psize_u=detector_psize_u,
        )
        return baseline + scale * self.residual_kernel.to(
            device=baseline.device, dtype=dtype
        )

    def regularization_loss(
        self,
        geometry=None,
        dc_weight: float = 1.0,
        residual_weight: float = 1.0,
    ) -> torch.Tensor:
        """Lightweight regularization to keep the learned kernel derivative-like."""

        device = self.residual_kernel.device
        dtype = self.residual_kernel.dtype

        residual_penalty = self.residual_kernel.pow(2).mean()
        if geometry is None:
            return residual_weight * residual_penalty

        kernel = self.effective_kernel(geometry=geometry, device=device, dtype=dtype)
        if self.parameterization == self.ABSOLUTE_PARAMETERIZATION:
            dc_penalty = kernel.sum(dim=(2, 3, 4)).pow(2).mean()
        else:
            dc_penalty = (
                (kernel / self.residual_scale(geometry))
                .sum(dim=(2, 3, 4))
                .pow(2)
                .mean()
            )
        return residual_weight * residual_penalty + dc_weight * dc_penalty

    def forward(
        self,
        sinogram: torch.Tensor,
        geometry: Any | None = None,
        *,
        delta_s: float | None = None,
        detector_psize_u: float | None = None,
        row_coords: np.ndarray | torch.Tensor | None = None,
        sdd: float | None = None,
        compute_device: Optional[str | torch.device] = None,
        cf1_output_on_cpu: bool = False,
    ) -> torch.Tensor:
        """Apply CF1 using either a geometry object or KatNet CF1 arguments."""
        if geometry is not None:
            delta_s = float(geometry.delta_s)
            detector_psize_u = float(geometry.detector_psize_u)
            row_coords = geometry.cf1_row_coords
            sdd = float(geometry.sdd)
        if (
            delta_s is None
            or detector_psize_u is None
            or row_coords is None
            or sdd is None
        ):
            raise ValueError(
                "CF1 requires geometry or delta_s, detector_psize_u, "
                "row_coords, and sdd"
            )
        device = torch.device(compute_device) if compute_device is not None else sinogram.device
        dtype = torch.float32
        sinogram = sinogram.to(device=device, dtype=dtype)

        views, n_w, n_alpha = sinogram.shape
        batch_tensor = sinogram.unsqueeze(0).unsqueeze(0)

        # Match the original CF1 behavior for very short view sequences.
        if views < 2:
            d_derivative_term = torch.zeros(
                (1, 1, views, n_w, n_alpha), dtype=dtype, device=device
            )
        else:
            kernel = self.effective_kernel(
                delta_s=delta_s,
                detector_psize_u=detector_psize_u,
                device=device,
                dtype=dtype,
            )
            padded_batch = F.pad(
                batch_tensor,
                (
                    self.pad_alpha,
                    self.pad_alpha,
                    self.pad_w,
                    self.pad_w,
                    self.pad_lambda,
                    self.pad_lambda,
                ),
                mode="replicate",
            )
            d_derivative_term = F.conv3d(padded_batch, kernel, padding=0)
            # Replicate-extend the trailing forward-difference boundary slots
            # (out-of-place for autograd safety) so truncated non-zero edges
            # never introduce a boundary derivative spike or cliff.
            if n_alpha >= 2:
                d_derivative_term = torch.cat(
                    (d_derivative_term[:, :, :, :, :-1], d_derivative_term[:, :, :, :, -2:-1]),
                    dim=4,
                )
            d_derivative_term = torch.cat(
                (d_derivative_term[:, :, :-1, :, :], d_derivative_term[:, :, -2:-1, :, :]),
                dim=2,
            )

        row_coords = torch.as_tensor(
            row_coords, dtype=dtype, device=device
        ).reshape(-1)
        row_sqr = row_coords[:, None].pow(2).expand(n_w, n_alpha)
        sqrt_term = torch.sqrt(
            torch.clamp((float(sdd) ** 2) + row_sqr, min=self.eps)
        )
        weighted_term = d_derivative_term * (float(sdd) / sqrt_term)

        g1_out = weighted_term[0, 0, :, :, :]
        if cf1_output_on_cpu:
            g1_out = g1_out.cpu()
        return g1_out
