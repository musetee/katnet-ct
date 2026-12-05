"""Losses used to train the frequency-domain reconstruction adapter."""

from .filter_adaptation_loss import FilterRegularizationLoss
from .nnps_loss import DifferentiableNNPSLoss
from .roi_spectral_loss import ROISpectralRegLoss
from .task_based_filter_loss import TaskBasedFilterLoss

__all__ = [
    "DifferentiableNNPSLoss",
    "FilterRegularizationLoss",
    "ROISpectralRegLoss",
    "TaskBasedFilterLoss",
]
