"""Reference-free phantom task metrics for learnable reconstruction filters."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


def _xywh(value: Any, name: str) -> tuple[int, int, int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 4
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
    ):
        raise ValueError(f"{name} must be [x, y, width, height] integers")
    x, y, width, height = (int(item) for item in value)
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError(f"{name} must have nonnegative origin and positive size")
    return x, y, width, height


def _crop(image: torch.Tensor, box: tuple[int, int, int, int], name: str) -> torch.Tensor:
    x, y, width, height = box
    if y + height > image.shape[-2] or x + width > image.shape[-1]:
        raise ValueError(
            f"{name} {box} exceeds reconstructed image shape {tuple(image.shape[-2:])}"
        )
    return image[y : y + height, x : x + width]


def _erode_box(
    box: tuple[int, int, int, int], margin: int, name: str
) -> tuple[int, int, int, int]:
    x, y, width, height = box
    if margin < 0 or 2 * margin >= min(width, height):
        raise ValueError(f"{name} erosion margin leaves an empty ROI")
    return x + margin, y + margin, width - 2 * margin, height - 2 * margin


def _mean(values: Iterable[torch.Tensor], name: str) -> torch.Tensor:
    values = list(values)
    if not values:
        raise ValueError(f"No values were available for {name}")
    return torch.stack(values).mean()


def _frequency_key(frequency_lp_cm: float) -> str:
    return f"ctf_lp_cm_{float(frequency_lp_cm):g}"


class TaskBasedFilterLoss(nn.Module):
    """Compute CNR, line-pair modulation, and water-uniformity objectives.

    Metrics are calculated independently for each configured slice and ROI,
    then averaged. No reference image is accepted by this module.
    """

    MODES = {"contrast", "sharpness", "denoising"}

    def __init__(
        self,
        roi_config: list[dict[str, Any]],
        targets: dict[str, Any],
        *,
        mode: str,
        primary_weight: float = 1.0,
        constraint_weight: float = 10.0,
        hu_anchor_weight: float = 0.0,
        hu_anchor_scale: float = 100.0,
        eps: float = 1.0e-6,
    ) -> None:
        super().__init__()
        self.mode = str(mode).lower()
        if self.mode not in self.MODES:
            raise ValueError("task mode must be contrast, sharpness, or denoising")
        if not isinstance(roi_config, list) or not roi_config:
            raise ValueError("roi must be a non-empty list")
        if not isinstance(targets, dict):
            raise ValueError("targets must be a mapping")
        self.rois = [self._normalize_roi(item, index) for index, item in enumerate(roi_config)]
        configured_modes = {item["mode"] for item in self.rois}
        if self.mode not in configured_modes:
            raise ValueError(
                f"Task mode {self.mode!r} requires at least one matching ROI entry"
            )
        self.targets = dict(targets)
        if self.targets.get("source", "baseline_relative") != "baseline_relative":
            raise ValueError("targets.source must be baseline_relative")
        for name, default in (
            ("contrast_min_relative_cnr", 1.0),
            ("contrast_min_relative_delta_hu", 1.0),
            ("contrast_max_relative_background_sd", 1.0),
            ("denoising_max_relative_sd", 1.0),
        ):
            if float(self.targets.get(name, default)) <= 0:
                raise ValueError(f"targets.{name} must be positive")
        self.contrast_weights = {
            "cnr": float(self.targets.get("contrast_cnr_weight", 1.0)),
            "delta_hu": float(self.targets.get("contrast_delta_hu_weight", 1.0)),
            "background_sd": float(
                self.targets.get("contrast_background_sd_weight", 1.0)
            ),
        }
        if any(value < 0 for value in self.contrast_weights.values()):
            raise ValueError("contrast target weights must be nonnegative")
        if self.mode == "contrast" and sum(self.contrast_weights.values()) <= 0:
            raise ValueError("at least one contrast target weight must be positive")
        sharpness_target = self.targets.get("sharpness_min_relative_ctf", 0.95)
        sharpness_values = (
            sharpness_target.values()
            if isinstance(sharpness_target, dict)
            else [sharpness_target]
        )
        if any(float(value) <= 0 for value in sharpness_values):
            raise ValueError("targets.sharpness_min_relative_ctf must be positive")
        self.primary_weight = float(primary_weight)
        self.constraint_weight = float(constraint_weight)
        self.hu_anchor_weight = float(hu_anchor_weight)
        self.hu_anchor_scale = float(hu_anchor_scale)
        self.eps = float(eps)
        if min(self.primary_weight, self.constraint_weight, self.hu_anchor_weight) < 0:
            raise ValueError("task loss weights must be nonnegative")
        if self.hu_anchor_scale <= 0 or self.eps <= 0:
            raise ValueError("hu_anchor_scale and eps must be positive")
        self._baseline: dict[str, torch.Tensor] | None = None

    @staticmethod
    def _normalize_roi(item: Any, index: int) -> dict[str, Any]:
        if not isinstance(item, dict):
            raise ValueError(f"roi[{index}] must be a mapping")
        result = {str(key).replace("-", "_"): value for key, value in item.items()}
        mode = str(result.get("mode", "")).lower()
        if mode not in TaskBasedFilterLoss.MODES:
            raise ValueError(f"roi[{index}].mode is invalid")
        slices = result.get("slice_indices")
        if (
            not isinstance(slices, list)
            or not slices
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in slices)
            or len(slices) != len(set(slices))
        ):
            raise ValueError(f"roi[{index}].slice_indices must contain distinct nonnegative integers")
        result["mode"] = mode
        result["slice_indices"] = [int(value) for value in slices]
        result["roi"] = _xywh(result.get("roi"), f"roi[{index}].roi")
        if mode == "contrast":
            backgrounds = result.get("background_rois")
            if not isinstance(backgrounds, list) or not backgrounds:
                raise ValueError(f"roi[{index}].background_rois must be non-empty")
            result["background_rois"] = [
                _xywh(value, f"roi[{index}].background_rois") for value in backgrounds
            ]
            margin = result.get("boundary_margin_pixels", 0)
            if isinstance(margin, bool) or not isinstance(margin, int):
                raise ValueError("boundary_margin_pixels must be an integer")
            result["boundary_margin_pixels"] = int(margin)
        elif mode == "sharpness":
            orientation = str(result.get("line_orientation", "")).lower()
            if orientation not in {"horizontal", "vertical"}:
                raise ValueError("line_orientation must be horizontal or vertical")
            frequencies = result.get("line_pair_frequencies_lp_cm")
            if not isinstance(frequencies, list) or not frequencies:
                raise ValueError("line_pair_frequencies_lp_cm must be non-empty")
            frequencies = [float(value) for value in frequencies]
            if any(value <= 0 for value in frequencies):
                raise ValueError("line-pair frequencies must be positive")
            critical = result.get("critical_frequencies_lp_cm", frequencies)
            if not isinstance(critical, list) or not critical:
                raise ValueError("critical_frequencies_lp_cm must be non-empty")
            critical = [float(value) for value in critical]
            if any(not any(abs(value - known) < 1e-8 for known in frequencies) for value in critical):
                raise ValueError("critical frequencies must occur in line_pair_frequencies_lp_cm")
            spacing = result.get("pixel_spacing_mm")
            if spacing is None:
                raise ValueError("sharpness ROI requires pixel_spacing_mm")
            if isinstance(spacing, (list, tuple)):
                if len(spacing) != 2:
                    raise ValueError("pixel_spacing_mm must be a scalar or [row, column]")
                spacing = [float(value) for value in spacing]
            else:
                spacing = [float(spacing), float(spacing)]
            if min(spacing) <= 0:
                raise ValueError("pixel_spacing_mm must be positive")
            weights = result.get("frequency_weights", [1.0] * len(frequencies))
            if isinstance(weights, dict):
                weights = [float(weights.get(str(value), weights.get(value, 1.0))) for value in frequencies]
            if not isinstance(weights, list) or len(weights) != len(frequencies):
                raise ValueError("frequency_weights must match line_pair_frequencies_lp_cm")
            weights = [float(value) for value in weights]
            if any(value < 0 for value in weights) or sum(weights) <= 0:
                raise ValueError("frequency_weights must be nonnegative with a positive sum")
            result.update(
                line_orientation=orientation,
                line_pair_frequencies_lp_cm=frequencies,
                critical_frequencies_lp_cm=critical,
                pixel_spacing_mm=spacing,
                frequency_weights=weights,
            )
        else:
            metric = str(result.get("noise_metric", "detrended_sd")).lower()
            if metric not in {"sd", "mean_removed_sd", "detrended_sd"}:
                raise ValueError("noise_metric must be sd, mean_removed_sd, or detrended_sd")
            detrend = str(result.get("detrend", "mean")).lower()
            if detrend not in {"none", "mean", "plane"}:
                raise ValueError("detrend must be none, mean, or plane")
            result.update(
                noise_metric=metric,
                detrend=detrend,
                hu_target=float(result.get("hu_target", 0.0)),
            )
        return result

    @property
    def required_slice_indices(self) -> list[int]:
        return sorted({index for roi in self.rois for index in roi["slice_indices"]})

    def set_baseline(self, metrics: dict[str, torch.Tensor]) -> None:
        configured_modes = {roi["mode"] for roi in self.rois}
        required: set[str] = set()
        if "contrast" in configured_modes:
            required.update(
                {"contrast_cnr", "contrast_delta_hu", "contrast_background_sd"}
            )
        if "denoising" in configured_modes:
            required.add("denoising_sd")
        required.update(
            _frequency_key(frequency)
            for roi in self.rois
            if roi["mode"] == "sharpness"
            for frequency in roi["critical_frequencies_lp_cm"]
        )
        missing = required - set(metrics)
        if missing:
            raise ValueError(f"Baseline metrics are missing: {sorted(missing)}")
        self._baseline = {
            key: value.detach().clone() for key, value in metrics.items()
        }

    def _contrast_metrics(self, image: torch.Tensor, roi: dict[str, Any]) -> dict[str, torch.Tensor]:
        insert_box = _erode_box(
            roi["roi"], roi["boundary_margin_pixels"], "contrast insert ROI"
        )
        insert = _crop(image, insert_box, "contrast insert ROI")
        background = torch.cat(
            [
                _crop(image, box, "contrast background ROI").reshape(-1)
                for box in roi["background_rois"]
            ]
        )
        insert_mean = insert.mean()
        background_mean = background.mean()
        background_sd = background.std(unbiased=False)
        delta = (insert_mean - background_mean).abs()
        return {
            "contrast_insert_mean_hu": insert_mean,
            "contrast_background_mean_hu": background_mean,
            "contrast_delta_hu": delta,
            "contrast_background_sd": background_sd,
            "contrast_cnr": delta / (background_sd + self.eps),
        }

    def _sharpness_metrics(self, image: torch.Tensor, roi: dict[str, Any]) -> dict[str, torch.Tensor]:
        crop = _crop(image, roi["roi"], "sharpness ROI")
        if roi["line_orientation"] == "vertical":
            profile = crop.mean(dim=0)
            spacing = roi["pixel_spacing_mm"][1]
        else:
            profile = crop.mean(dim=1)
            spacing = roi["pixel_spacing_mm"][0]
        profile = profile - profile.mean()
        position = torch.arange(
            profile.numel(), device=profile.device, dtype=profile.dtype
        ) * spacing
        result: dict[str, torch.Tensor] = {}
        for frequency in roi["line_pair_frequencies_lp_cm"]:
            cycles_per_mm = frequency / 10.0
            phase = 2.0 * torch.pi * cycles_per_mm * position
            cosine = 2.0 * torch.mean(profile * torch.cos(phase))
            sine = 2.0 * torch.mean(profile * torch.sin(phase))
            result[_frequency_key(frequency)] = torch.sqrt(
                cosine.square() + sine.square() + self.eps**2
            )
        return result

    @staticmethod
    def _plane_detrend(crop: torch.Tensor) -> torch.Tensor:
        height, width = crop.shape
        y, x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=crop.device, dtype=crop.dtype),
            torch.linspace(-1.0, 1.0, width, device=crop.device, dtype=crop.dtype),
            indexing="ij",
        )
        design = torch.stack((x.reshape(-1), y.reshape(-1), torch.ones_like(x).reshape(-1)), dim=1)
        values = crop.reshape(-1, 1)
        coefficients = torch.linalg.pinv(design) @ values
        return (values - design @ coefficients).reshape_as(crop)

    def _denoising_metrics(self, image: torch.Tensor, roi: dict[str, Any]) -> dict[str, torch.Tensor]:
        crop = _crop(image, roi["roi"], "denoising ROI")
        mean_hu = crop.mean()
        if roi["detrend"] == "plane":
            residual = self._plane_detrend(crop)
        elif roi["detrend"] == "mean" or roi["noise_metric"] == "mean_removed_sd":
            residual = crop - mean_hu
        else:
            residual = crop
        sd = residual.std(unbiased=False)
        uniformity = torch.quantile(crop.reshape(-1), 0.95) - torch.quantile(
            crop.reshape(-1), 0.05
        )
        return {
            "denoising_sd": sd,
            "denoising_uniformity_p95_p5": uniformity,
            "denoising_mean_hu": mean_hu,
            "denoising_hu_deviation": (mean_hu - roi["hu_target"]).abs(),
        }

    def compute_metrics(
        self, images: torch.Tensor, slice_indices: list[int]
    ) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
        if images.ndim != 3 or images.shape[0] != len(slice_indices):
            raise ValueError("images must have shape (slices, height, width)")
        if len(slice_indices) != len(set(slice_indices)):
            raise ValueError("slice_indices must be unique")
        image_by_index = {index: images[position] for position, index in enumerate(slice_indices)}
        collected: dict[str, list[torch.Tensor]] = defaultdict(list)
        per_slice: list[dict[str, Any]] = []
        for roi_number, roi in enumerate(self.rois):
            for slice_index in roi["slice_indices"]:
                if slice_index not in image_by_index:
                    raise ValueError(f"Reconstruction is missing configured slice {slice_index}")
                image = image_by_index[slice_index]
                if roi["mode"] == "contrast":
                    values = self._contrast_metrics(image, roi)
                elif roi["mode"] == "sharpness":
                    values = self._sharpness_metrics(image, roi)
                else:
                    values = self._denoising_metrics(image, roi)
                for key, value in values.items():
                    collected[key].append(value)
                per_slice.append(
                    {
                        "roi_index": roi_number,
                        "mode": roi["mode"],
                        "slice_index": slice_index,
                        **values,
                    }
                )
        aggregate = {key: _mean(values, key) for key, values in collected.items()}
        return aggregate, per_slice

    def _sharpness_target(self, key: str) -> float:
        configured = self.targets.get("sharpness_min_relative_ctf", 0.95)
        if isinstance(configured, dict):
            frequency = key.removeprefix("ctf_lp_cm_")
            return float(
                configured.get(
                    frequency,
                    configured.get(float(frequency), configured.get(key, 0.95)),
                )
            )
        return float(configured)

    def forward(
        self, images: torch.Tensor, slice_indices: list[int]
    ) -> dict[str, Any]:
        if self._baseline is None:
            raise RuntimeError("Call set_baseline() before computing the task loss")
        metrics, per_slice = self.compute_metrics(images, slice_indices)
        baseline = self._baseline
        relative = {
            key: value / baseline[key].abs().clamp_min(self.eps)
            for key, value in metrics.items()
            if key in baseline and (
                key in {
                    "contrast_cnr",
                    "contrast_delta_hu",
                    "contrast_background_sd",
                    "denoising_sd",
                }
                or key.startswith("ctf_lp_cm_")
            )
        }
        contrast_target = float(self.targets.get("contrast_min_relative_cnr", 1.0))
        contrast_delta_target = float(
            self.targets.get("contrast_min_relative_delta_hu", 1.0)
        )
        contrast_noise_target = float(
            self.targets.get("contrast_max_relative_background_sd", 1.0)
        )
        noise_target = float(self.targets.get("denoising_max_relative_sd", 1.0))
        terms: dict[str, torch.Tensor] = {}
        loss_components: dict[str, torch.Tensor] = {}
        if "contrast_cnr" in relative:
            loss_components["contrast_cnr"] = F.relu(
                contrast_target - relative["contrast_cnr"]
            ).square()
            loss_components["contrast_delta_hu"] = F.relu(
                contrast_delta_target - relative["contrast_delta_hu"]
            ).square()
            loss_components["contrast_background_sd"] = F.relu(
                relative["contrast_background_sd"] - contrast_noise_target
            ).square()
            contrast_weight_sum = sum(self.contrast_weights.values())
            terms["contrast"] = sum(
                self.contrast_weights[name] * loss_components[f"contrast_{name}"]
                for name in self.contrast_weights
            ) / max(contrast_weight_sum, self.eps)
        if "denoising_sd" in relative:
            terms["denoising"] = F.relu(
                relative["denoising_sd"] - noise_target
            ).square()

        sharp_terms = []
        sharp_term_weights = []
        sharp_scores = []
        sharp_weights = []
        for roi in self.rois:
            if roi["mode"] != "sharpness":
                continue
            for frequency, weight in zip(
                roi["line_pair_frequencies_lp_cm"], roi["frequency_weights"]
            ):
                key = _frequency_key(frequency)
                if frequency in roi["critical_frequencies_lp_cm"]:
                    sharp_terms.append(weight * F.relu(self._sharpness_target(key) - relative[key]).square())
                    sharp_term_weights.append(weight)
                sharp_scores.append(weight * relative[key])
                sharp_weights.append(weight)
        if sharp_terms:
            terms["sharpness"] = torch.stack(sharp_terms).sum() / max(
                sum(sharp_term_weights), self.eps
            )
        sharpness_score = (
            torch.stack(sharp_scores).sum() / max(sum(sharp_weights), self.eps)
            if sharp_scores
            else images.new_zeros(())
        )
        primary = terms[self.mode]
        constraint_terms = [value for key, value in terms.items() if key != self.mode]
        constraints = (
            torch.stack(constraint_terms).sum()
            if constraint_terms
            else images.new_zeros(())
        )
        hu_anchor = metrics.get("denoising_hu_deviation", images.new_zeros(())) / self.hu_anchor_scale
        total = (
            self.primary_weight * primary
            + self.constraint_weight * constraints
            + self.hu_anchor_weight * hu_anchor
        )
        if self.mode == "contrast":
            contrast_attainment = []
            if self.contrast_weights["cnr"] > 0:
                contrast_attainment.append(relative["contrast_cnr"] / contrast_target)
            if self.contrast_weights["delta_hu"] > 0:
                contrast_attainment.append(
                    relative["contrast_delta_hu"] / contrast_delta_target
                )
            if self.contrast_weights["background_sd"] > 0:
                contrast_attainment.append(
                    contrast_noise_target
                    / relative["contrast_background_sd"].clamp_min(self.eps)
                )
            # Maximizing the weakest target prevents checkpoint selection from
            # preferring higher CNR at the cost of excessive background noise.
            primary_score = torch.stack(contrast_attainment).min()
        elif self.mode == "sharpness":
            primary_score = sharpness_score
        else:
            primary_score = -relative["denoising_sd"]
        constraints_satisfied = all(float(value.detach()) <= 1.0e-12 for value in constraint_terms)
        targets_satisfied = float(primary.detach()) <= 1.0e-12
        return {
            "loss": total,
            "loss_primary": primary,
            "loss_constraints": constraints,
            "loss_hu_anchor": hu_anchor,
            "metrics": metrics,
            "relative_metrics": relative,
            "loss_components": loss_components,
            "per_slice": per_slice,
            "primary_score": primary_score,
            "relative_sharpness_score": sharpness_score,
            "constraints_satisfied": constraints_satisfied,
            "targets_satisfied": targets_satisfied,
        }


__all__ = ["TaskBasedFilterLoss"]
