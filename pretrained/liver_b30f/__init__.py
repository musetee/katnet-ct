"""Load a compact CF4 filter from numeric JSON, without a training checkpoint."""
import json
import math
from pathlib import Path

import torch

from KatNet.train.learnable_hilbert_window import LearnableHilbertWindow


def load_window(path, *, device="cpu"):
    """Build the frozen 32-knot filter for inference."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = {"raw_freq_knots", "max_gain_change", "initial_filter_name",
            "preserve_low_frequency_knots", "adaptation_strength"}
    if not isinstance(data, dict) or set(data) != keys:
        raise ValueError("Unexpected filter fields")
    knots = data.pop("raw_freq_knots")
    if (not isinstance(knots, list) or len(knots) != 32 or
            not all(type(v) in (float, int) and math.isfinite(v) for v in knots)):
        raise ValueError("Expected 32 finite raw knot values")
    if (type(data["preserve_low_frequency_knots"]) is not int or
            not isinstance(data["initial_filter_name"], str) or
            any(type(data[k]) not in (int, float) for k in ("max_gain_change", "adaptation_strength"))):
        raise ValueError("Invalid filter settings")
    model = LearnableHilbertWindow(n_freq_knots=32, **data).float().requires_grad_(False)
    model.raw_freq_knots.copy_(torch.tensor(knots, dtype=torch.float32))
    if not torch.isfinite(model.raw_freq_knots).all():
        raise ValueError("Knot values must fit in float32")
    model.knot_gains()  # Validate the base filter name.
    return model.eval().to(device)
