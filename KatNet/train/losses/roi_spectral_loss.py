"""Local texture power-spectrum regularization on aligned output-image ROIs.

This compares texture (including residual anatomy), not a pure-noise NPS.
Coordinates refer to the final output; slices are zero-based volume indices.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from numbers import Integral

import torch
from torch import nn


class ROISpectralRegLoss(nn.Module):
    """Match directional spectral shape and fluctuation energy per ROI-slice.

    Accepts ``(N, H, W)`` or ``(N, 1, H, W)`` images and one case ID and
    global slice index per image. Use the same fixed linear intensity scale
    for prediction and target. Call :meth:`validate_dataset` before training.
    """

    def __init__(
        self,
        roi_by_case: Mapping[str, Sequence[Mapping]],
        *,
        shape_weight: float = 1.0,
        energy_weight: float = 0.1,
        detrend: str = "linear",
        window: str = "hann",
        eps: float = 1.0e-8,
    ) -> None:
        super().__init__()
        for name, value in (("shape_weight", shape_weight), ("energy_weight", energy_weight)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        if detrend != "linear" or window != "hann":
            raise ValueError("ROI spectral loss supports only detrend='linear', window='hann'")
        if not isinstance(roi_by_case, Mapping):
            raise ValueError("reg_loss.roi_by_case must be a mapping")
        self.shape_weight, self.energy_weight, self.eps = shape_weight, energy_weight, eps
        self.roi_by_case = {}
        for case_id, entries in roi_by_case.items():
            if not isinstance(case_id, str) or not case_id or case_id != case_id.strip():
                raise ValueError("ROI case IDs must be nonempty strings without surrounding whitespace")
            if not isinstance(entries, (list, tuple)):
                raise ValueError(f"ROIs for {case_id} must be a list")
            rois = []
            for index, entry in enumerate(entries):
                label = f"ROI {case_id}[{index}]"
                if not isinstance(entry, Mapping) or set(entry) != {"xywh", "slice_range"}:
                    raise ValueError(f"{label} requires exactly xywh and slice_range")
                xywh = self._integers(entry["xywh"], 4, f"{label}.xywh")
                slices = self._integers(entry["slice_range"], 2, f"{label}.slice_range")
                x, y, width, height = xywh
                if x < 0 or y < 0 or width < 3 or height < 3:
                    raise ValueError(f"{label}: x/y must be nonnegative and Hann ROI width/height >= 3")
                if slices[0] < 0 or slices[1] < slices[0]:
                    raise ValueError(f"{label}: slice_range must be nonnegative and ordered (inclusive)")
                rois.append((xywh, slices))
            self.roi_by_case[case_id] = tuple(rois)
        self._basis_cache = {}
        self._volume_shapes = {}

    @staticmethod
    def _integers(value, length: int, label: str) -> tuple[int, ...]:
        if (not isinstance(value, (list, tuple, torch.Size)) or len(value) != length
                or any(isinstance(v, bool) or not isinstance(v, Integral) for v in value)):
            raise ValueError(f"{label} must contain {length} integers")
        return tuple(int(v) for v in value)

    @classmethod
    def from_config(cls, config: Mapping) -> "ROISpectralRegLoss":
        if not isinstance(config, Mapping):
            raise ValueError("loss.reg_loss must be a mapping when enabled")
        options = dict(config)
        if options.pop("type", "roi_spectral") != "roi_spectral":
            raise ValueError("reg_loss.type must be 'roi_spectral'")
        unknown = set(options) - {"roi_by_case", "shape_weight", "energy_weight", "detrend", "window", "eps"}
        if unknown:
            raise ValueError(f"Unknown reg_loss options: {sorted(unknown)}")
        if "roi_by_case" not in options:
            raise ValueError("reg_loss.roi_by_case is required when enabled")
        return cls(**options)

    def validate_case_ids(self, case_ids: Sequence[str]) -> None:
        unknown = set(self.roi_by_case) - set(case_ids)
        if unknown:
            raise ValueError(f"ROI case IDs not found in training dataset: {sorted(unknown)}")

    def validate_volume(self, case_id: str, shape: Sequence[int]) -> int:
        """Validate final ``(Z, H, W)`` bounds and return the ROI-slice count."""
        depth, height, width = self._integers(tuple(shape), 3, f"Volume {case_id} shape")
        if min(depth, height, width) <= 0:
            raise ValueError(f"Volume {case_id} dimensions must be positive")
        count = 0
        for (x, y, w, h), (first, last) in self.roi_by_case.get(case_id, ()):
            if x + w > width or y + h > height or last >= depth:
                raise ValueError(f"ROI for {case_id} is out of bounds for volume {tuple(shape)}: "
                                 f"xywh={(x, y, w, h)}, slice_range={(first, last)}")
            count += last - first + 1
        self._volume_shapes[case_id] = (depth, height, width)
        return count

    def validate_dataset(self, volume_shapes: Mapping[str, Sequence[int]]) -> int:
        self.validate_case_ids(list(volume_shapes))
        count = sum(self.validate_volume(case_id, shape) for case_id, shape in volume_shapes.items())
        if count == 0:
            raise ValueError("Reg is enabled but the training dataset contains no usable ROI")
        return count

    def _basis(self, height: int, width: int, device: torch.device):
        key = (height, width, device)
        if key not in self._basis_cache:
            y, x = torch.meshgrid(
                torch.linspace(-1, 1, height, device=device, dtype=torch.float32),
                torch.linspace(-1, 1, width, device=device, dtype=torch.float32), indexing="ij",
            )
            design = torch.stack((torch.ones_like(x), x, y), dim=-1).reshape(-1, 3)
            hann = (torch.hann_window(height, periodic=False, device=device, dtype=torch.float32)[:, None]
                    * torch.hann_window(width, periodic=False, device=device, dtype=torch.float32)[None, :])
            self._basis_cache[key] = design, torch.linalg.pinv(design), hann, hann.square().sum()
        return self._basis_cache[key]

    def _spectrum(self, crop: torch.Tensor):
        design, inverse, hann, window_energy = self._basis(*crop.shape, crop.device)
        # Center first for numerical stability with large HU offsets; the
        # subsequent plane fit still removes exactly the same linear subspace.
        flat = crop.float().reshape(-1)
        centered = flat - flat.mean()
        residual = (centered - design @ (inverse @ centered)).reshape(crop.shape)
        power = torch.fft.fft2(hann * residual, norm="ortho").abs().square() / window_energy
        energy = power.sum()
        return power / (energy + self.eps), energy

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        case_ids: Sequence[str],
        global_slice_indices: Sequence[int] | torch.Tensor,
        *,
        spatially_transformed: bool = False,
    ) -> dict[str, torch.Tensor | int]:
        if spatially_transformed:
            raise ValueError("ROI coordinates require aligned final images; crop/resize/flip mapping is unsupported")
        if pred.shape != target.shape or pred.device != target.device:
            raise ValueError("pred and target must have identical shapes and devices")
        if pred.ndim == 4 and pred.shape[1] == 1:
            pred, target = pred[:, 0], target[:, 0]
        if pred.ndim != 3 or not pred.is_floating_point() or not target.is_floating_point():
            raise ValueError("pred and target must be floating images of shape (N,H,W) or (N,1,H,W)")
        if isinstance(global_slice_indices, torch.Tensor):
            global_slice_indices = global_slice_indices.tolist()
        indices = self._integers(tuple(global_slice_indices), pred.shape[0], "global_slice_indices")
        if isinstance(case_ids, str) or len(case_ids) != pred.shape[0] or any(i < 0 for i in indices):
            raise ValueError("Supply one case ID and nonnegative global slice index per image")
        shapes, energies = [], []
        with torch.autocast(device_type=pred.device.type, enabled=False):
            for batch_index, (case_id, slice_index) in enumerate(zip(case_ids, indices)):
                if case_id in self._volume_shapes:
                    depth, height, width = self._volume_shapes[case_id]
                    if slice_index >= depth or tuple(pred.shape[-2:]) != (height, width):
                        raise ValueError(f"Image shape or global slice index differs from validated volume {case_id}")
                for (x, y, w, h), (first, last) in self.roi_by_case.get(case_id, ()):
                    if x + w > pred.shape[-1] or y + h > pred.shape[-2]:
                        raise ValueError(f"ROI for {case_id} is out of bounds for image {tuple(pred.shape[-2:])}")
                    if not first <= slice_index <= last:
                        continue
                    q_pred, e_pred = self._spectrum(pred[batch_index, y:y+h, x:x+w])
                    with torch.no_grad():
                        q_target, e_target = self._spectrum(target[batch_index, y:y+h, x:x+w])
                    shapes.append((q_pred - q_target).abs().sum())
                    energies.append(((e_pred + self.eps).log() - (e_target + self.eps).log()).abs())
            # An empty differentiable sum allows Reg-only backward on skipped
            # batches, without scanning image pixels or running preprocessing.
            zero = pred[:0].sum(dtype=torch.float32)
            shape = torch.stack(shapes).mean() if shapes else zero
            energy = torch.stack(energies).mean() if energies else zero
            loss = self.shape_weight * shape + self.energy_weight * energy
        if not torch.isfinite(loss):
            raise FloatingPointError("ROI spectral loss contains NaN or Inf")
        return {"loss_reg": loss, "loss_shape": shape, "loss_energy": energy,
                "valid_roi_count": len(shapes)}


def build_roi_spectral_loss(enabled: bool, config) -> ROISpectralRegLoss | None:
    """The disabled path does not inspect ROI configuration or create a module."""
    if not isinstance(enabled, bool):
        raise ValueError("use_reg_loss must be true or false")
    return ROISpectralRegLoss.from_config(config) if enabled else None


def summarize_roi_history(records: Sequence[Mapping]) -> dict[str, float | int]:
    """ROI-count-weighted statistics, excluding skipped batches/cases."""
    count = sum(record.get("valid_roi_count", 0) for record in records)
    summary = {key: sum(record.get(key, 0.0) * record.get("valid_roi_count", 0)
                        for record in records) / max(count, 1)
               for key in ("loss_reg", "loss_shape", "loss_energy", "loss_weighted_reg")}
    return {**summary, "valid_roi_count": count}
